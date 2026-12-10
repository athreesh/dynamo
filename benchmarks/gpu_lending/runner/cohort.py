# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Runs a cohort of lend/borrow/recall cycles under a controlled load.

The load holds a rate the reduced pool can carry while GPUs are lent, and
steps at each recall trigger to a rate that needs the whole pool, which is
what makes a recall endpoint certifiable. Cycles rotate over the pool's
slots. One JSON line per cycle and per recovery lets a stopped cohort resume.
"""

import fcntl
import json
import threading
import time
from dataclasses import asdict

from ..cycle.machine import run_cycle
from ..k8s.backend import KubeBackend

KILL_RESTORE = "kill_restore"  # delete the returning serving pod once, as a failed restore would
_LOCKS = {}  # pool lock files held by this process


class CohortBackend(KubeBackend):
    """A back end that moves the offered load with the cycle and can inject a fault."""

    def __init__(self, *args, load, low_rps, high_rps, **kwargs):
        super().__init__(*args, **kwargs)
        self.load, self.low_rps, self.high_rps, self.inject = load, low_rps, high_rps, None

    def drain_serving(self, deadline):
        self.load.rate_rps = self.low_rps  # the pool is about to shrink
        super().drain_serving(deadline)

    def stop_borrower(self, deadline):
        self.load.rate_rps = self.high_rps  # the demand that calls the GPU back
        super().stop_borrower(deadline)

    def start_serving(self, deadline):
        super().start_serving(deadline)
        if self.inject == KILL_RESTORE:
            self.inject = None
            self.kube.delete_pod(self.serving_name, self.serving_uid)


def audit(kube, backends):
    """Stop unless the labelled pods are exactly the ones the cohort tracks.

    A create whose response was lost leaves an untracked pod holding a GPU.
    Nothing is deleted here: the mismatch is reported and the run stops.
    """
    items = json.loads(kube.kubectl("get", "pods", "-l", "role in (serving,borrower)", "-o", "json"))["items"]
    found = {p["metadata"]["name"] for p in items}
    tracked = {name for b in backends for name in (b.serving_name, b.borrower_name) if name}
    if found != tracked:
        raise RuntimeError(f"untracked pods {sorted(found - tracked)}, missing pods {sorted(tracked - found)}")


def recover(backend, timeout_s, clock=time):
    """Put a slot back in service after a failed cycle. Returns True if it had to act."""
    if backend.serving_name in backend.gateway.replicas:
        return False
    deadline = clock.monotonic() + timeout_s
    backend.confirm_released(deadline)  # a borrower removed by cleanup must be gone before anything is created
    if backend.serving_name is not None and backend.kube.pod(backend.serving_name) is not None:
        try:
            backend.wait_engine_ready(deadline)
        except Exception:  # noqa: BLE001 - a pod that will not come up is replaced
            backend.kube.delete_pod(backend.serving_name, backend.serving_uid)
            backend._released("recovery", backend.serving_name, backend.serving_uid, backend.serving_gpu, deadline)
            backend.serving_name = None
    elif backend.serving_name is not None:
        backend.serving_name = None  # the pod is already gone
    if backend.serving_name is None:
        backend.generation += 1
        backend.start_serving(deadline)
        backend.wait_engine_ready(deadline)
    backend.first_token(deadline)
    return True


def check_start(out_dir, settings, ready_pods):
    """Refuse to start or resume unless the pool and settings are the cohort's own.

    Takes the pool's lock first (the ledger directory is shared by every
    runner of a pool, whatever its output directory). The first start
    records the settings; a resume with different ones, or with fewer
    replicas ready, would mix recalls measured under different conditions.
    """
    path = f"{settings['ledger_dir']}/pool.lock"
    if path not in _LOCKS:
        fcntl.flock(lock := open(path, "w"), fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises if another runner holds it
        _LOCKS[path] = lock
    if ready_pods != settings["pool_size"]:
        raise RuntimeError(f"{ready_pods} serving replicas are ready; the cohort needs {settings['pool_size']}")
    path = f"{out_dir}/settings.json"
    try:
        with open(path) as stream:
            recorded = json.load(stream)
    except FileNotFoundError:
        with open(path, "w") as stream:
            json.dump(settings, stream, sort_keys=True)
        return
    if recorded != settings:
        changed = sorted(k for k in set(recorded) | set(settings) if recorded.get(k) != settings.get(k))
        raise RuntimeError(f"settings differ from the recorded cohort in {changed}")


def completed(path):
    try:
        with open(path) as stream:
            records = [json.loads(line) for line in stream if line.strip()]
            return {r["cycle"]["cycle_id"] for r in records if "cycle" in r}
    except FileNotFoundError:
        return set()


def run_cohort(backends, kube, out_path, *, cycles, lease_s, concurrent=1, recall_timeout_s=300.0,
               recover_timeout_s=600.0, inject=None, settle_s=45.0, clock=time, cycle_clock=None,
               prefix="c"):  # fmt: skip
    """Run cycles in rounds of concurrent slots, rotating through backends.

    inject maps a cycle number to a fault. A round's cycles recall together.
    The cohort stops, and raises, on an audit mismatch or a failed recovery.
    """
    done, inject, number = completed(out_path), inject or {}, 0
    while number < cycles:
        batch = list(range(number, min(number + concurrent, cycles)))
        number += len(batch)
        todo = [n for n in batch if f"{prefix}{n:04d}" not in done]
        if not todo:
            continue
        audit(kube, backends)
        results = {}

        def one(n):
            backend = backends[n % len(backends)]
            backend.inject = inject.get(n)
            results[n] = (backend, run_cycle(backend, f"{prefix}{n:04d}", lease_s=lease_s,
                                             recall_timeout_s=recall_timeout_s, clock=cycle_clock))  # fmt: skip

        threads = [threading.Thread(target=one, args=(n,)) for n in todo]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        # Every attempt is on disk before any recovery is tried, so a recovery
        # that fails and stops the cohort cannot drop a recall from the record.
        with open(out_path, "a") as stream:
            for n in todo:
                backend, result = results[n]
                record = {"cycle": asdict(result), "slot": backend.slot, "injected": inject.get(n),
                          "concurrent": len(todo)}  # fmt: skip
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        for n in todo:
            backend, result = results[n]
            outcome = {"cycle_id": result.cycle_id, "slot": backend.slot, "acted": None, "error": None}
            try:
                outcome["acted"] = recover(backend, recover_timeout_s, clock)
            except Exception as error:  # noqa: BLE001 - recorded, then the cohort stops
                outcome["error"] = f"{type(error).__name__}: {error}"
            with open(out_path, "a") as stream:
                stream.write(json.dumps({"recovery": outcome}, sort_keys=True) + "\n")
            if outcome["error"]:
                raise RuntimeError(f"slot {backend.slot} could not be recovered: {outcome['error']}")
        clock.sleep(settle_s)  # let the pool run at the full-pool rate before the next lend


def main(argv=None):
    """In-cluster entry point: adopt the running serving pods and run a cohort."""
    import argparse
    import asyncio

    import aiohttp

    from ..k8s.host import HostObserver
    from ..k8s.kube import Kube
    from ..k8s.ledger import LedgerDir
    from ..load import client
    from ..load.gateway import Gateway
    from ..load.schedule import RateBlock, read_lengths
    from ..load.slo import Slo

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="JSON: kubeconfigs, namespaces, pool_size, slo, capacity_rps, serving, borrower")
    p.add_argument("--out", required=True, help="directory for cycles.jsonl and requests.jsonl")
    p.add_argument("--cycles", type=int, required=True)
    p.add_argument("--lease-s", type=float, default=180.0)
    p.add_argument("--concurrent", type=int, default=1)
    p.add_argument("--low", type=float, required=True, help="pool load, in replicas' worth, while GPUs are lent")
    p.add_argument("--high", type=float, required=True, help="pool load, in replicas' worth, from each recall trigger")
    p.add_argument("--inject", default="{}", help='JSON, cycle number to fault, e.g. {"3": "kill_restore"}')
    p.add_argument("--prefix", default="c")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    with open(a.config) as stream:
        c = json.load(stream)
    kube = Kube(c["virtual_kubeconfig"], c["namespace"])
    nvml = Kube(c["virtual_kubeconfig"], c["nvml_namespace"])
    agent = [n.split("/")[1] for n in nvml.kubectl("get", "pods", "-o", "name").split() if c["nvml_pod_prefix"] in n][0]
    host = HostObserver(Kube(c["host_kubeconfig"], c["host_namespace"]), nvml, agent, c["nvml_container"])
    lengths, _ = read_lengths(c["lengths"])
    capacity = c["capacity_rps"]
    load = RateBlock(lengths, a.high * capacity, seed=a.seed)
    requests = open(f"{a.out}/requests.jsonl", "a")

    async def serve():
        timeout = aiohttp.ClientTimeout(total=900)
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
            gateway = Gateway(Slo(**c["slo"]), client.sender(session, a.seed), capacity_rps=capacity,
                              probe=client.http_probe, seed=a.seed,
                              sink=lambda r: requests.write(json.dumps(asdict(r)) + "\n"))  # fmt: skip
            pods = json.loads(kube.kubectl("get", "pods", "-l", "role=serving", "-o", "json"))["items"]
            ready = sum(kube.is_ready(pod["metadata"]["name"]) for pod in pods)
            settings = {"low": a.low, "high": a.high, "lease_s": a.lease_s, "seed": a.seed,
                        "concurrent": a.concurrent, "prefix": a.prefix}  # fmt: skip
            check_start(a.out, {**c, **settings}, ready)
            backends = []
            for number, pod in enumerate(sorted(pods, key=lambda x: x["metadata"]["name"])):
                backend = CohortBackend(
                    kube, gateway, LedgerDir(c["ledger_dir"]), host, slot=f"slot{number}", mechanism=c["mechanism"],
                    serving=c["serving"], borrower=c["borrower"], load=load, low_rps=a.low * capacity,
                    high_rps=a.high * capacity,
                )  # fmt: skip
                backend.adopt(pod["metadata"]["name"])
                gateway.add(pod["metadata"]["name"], pod["status"]["podIP"])
                backends.append(backend)
            failure = []

            def cohort():
                try:
                    run_cohort(backends, kube, f"{a.out}/cycles.jsonl", cycles=a.cycles, lease_s=a.lease_s,
                               concurrent=a.concurrent, inject={int(k): v for k, v in json.loads(a.inject).items()},
                               prefix=a.prefix)  # fmt: skip
                except Exception as error:  # noqa: BLE001 - reported after the load stops
                    failure.append(error)
                finally:
                    load.stop()

            thread = threading.Thread(target=cohort)
            thread.start()
            await gateway.run(load)
            thread.join()
            if failure:
                raise failure[0]

    asyncio.run(serve())


if __name__ == "__main__":
    main()
