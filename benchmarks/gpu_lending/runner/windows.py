# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Live lending loop for one replay window, with lending on or off.

Once a second the loop measures demand, asks the hold controller (the same
one the offline harvest model uses) how many GPUs serving must hold, and
releases or recalls slots to match. The control arm of a pair runs the same
loop with ScaleOnlyBackend: serving scales down and back up identically, but
a released GPU stays idle, so the pair differs only in the borrower.
"""

import json
import os
import threading
import time
from dataclasses import asdict

from ..cycle.machine import Clock, run_cycle
from ..k8s.backend import KubeBackend
from .cohort import audit, recover

SERVING, LENT = "serving", "lent"


class LeaseClock(Clock):
    """The cycle's lease lasts until the loop asks for the GPU back."""

    def __init__(self, recall):
        self.recall = recall

    def sleep(self, seconds):
        self.recall.wait(seconds)


class WindowBackend(KubeBackend):
    """A replica counts as back once it takes traffic. Windows are judged on
    attainment over the whole replay, so a recall does not wait for the
    cohort's per-recall evidence, which light load would never supply."""

    def wait_recall_endpoint(self, deadline):
        return self.clock.monotonic_ns()


class ScaleOnlyBackend(WindowBackend):
    """The lending-off control: the same scale-down and scale-up, with no borrower."""

    def start_borrower(self, deadline):
        pass

    def borrower_first_token(self, deadline):
        pass

    def stop_borrower(self, deadline):
        pass

    def wait_device_released(self, deadline):
        pass


class Slot:
    def __init__(self, backend):
        self.backend, self.state = backend, SERVING
        self.recall, self.thread = threading.Event(), None
        backend.interrupted = self.recall.is_set  # a recall cuts a borrower's start short


class LendingLoop:
    def __init__(self, slots, gateway, controller, *, slots_per_replica, out_dir,
                 max_lease_s=6 * 3600.0, recall_timeout_s=300.0, recover_timeout_s=600.0, cycle_clock=None):  # fmt: skip
        """slots_per_replica: requests in flight that one replica carries at its calibrated capacity."""
        self.slots, self.gateway, self.controller = slots, gateway, controller
        self.slots_per_replica, self.out_dir = slots_per_replica, out_dir
        self.max_lease_s, self.recall_timeout_s, self.recover_timeout_s = max_lease_s, recall_timeout_s, recover_timeout_s
        self.cycle_clock, self.count, self.lock, self.failure = cycle_clock, 0, threading.Lock(), None

    def demand_gpus(self):
        return sum(self.gateway.in_flight.values()) / self.slots_per_replica

    def tick(self, t_s):
        """One control step. Returns the record written for this second."""
        demand = self.demand_gpus()
        hold = max(1, self.controller.update(t_s, demand))  # never lend the last replica
        if t_s < self.controller.window_s:
            hold = len(self.slots)  # no lending until a full look-back of demand has been seen
        serving = [s for s in self.slots if s.backend.serving_name in s.backend.gateway.replicas]  # routable now
        lent = [s for s in self.slots if s.state == LENT and not s.recall.is_set()]
        returning = sum(s.state == LENT and s.recall.is_set() for s in self.slots)  # already called back
        if self.failure is None:
            for slot in lent[: max(0, hold - len(serving) - returning)]:
                slot.recall.set()  # demand needs it back
            idle = [s for s in serving if s.state == SERVING and s.thread is None]
            for slot in idle[: max(0, len(serving) - hold)]:
                if self.failure is None:
                    self._lend(slot)
        routed = sum(s.backend.serving_name in s.backend.gateway.replicas for s in self.slots)
        record = {"t_s": t_s, "demand_gpus": round(demand, 3), "hold": hold, "serving": routed}
        with open(f"{self.out_dir}/control.jsonl", "a") as stream:
            stream.write(json.dumps(record) + "\n")
        return record

    def _lend(self, slot):
        slot.state, self.count = LENT, self.count + 1
        slot.recall.clear()
        cycle_id = f"w{self.count:05d}"

        def cycle():
            try:
                clock = self.cycle_clock or LeaseClock(slot.recall)
                result = run_cycle(slot.backend, cycle_id, lease_s=self.max_lease_s,
                                   recall_timeout_s=self.recall_timeout_s, clock=clock)  # fmt: skip
                with self.lock, open(f"{self.out_dir}/cycles.jsonl", "a") as stream:
                    record = {"cycle": asdict(result), "slot": slot.backend.slot}
                    stream.write(json.dumps(record, sort_keys=True) + "\n")  # on disk before any recovery
                acted = recover(slot.backend, self.recover_timeout_s)
                with self.lock, open(f"{self.out_dir}/cycles.jsonl", "a") as stream:
                    stream.write(json.dumps({"recovery": {"cycle_id": cycle_id, "acted": acted}}) + "\n")
            except Exception as error:  # noqa: BLE001 - stops further lending; the loop reports it
                self.failure = error
            finally:
                slot.state, slot.thread = SERVING, None

        slot.thread = threading.Thread(target=cycle)
        slot.thread.start()

    def run(self, duration_s, clock=time):
        """Tick once a second for duration_s, then call every lent GPU back and wait."""
        audit(self.slots[0].backend.kube, [s.backend for s in self.slots])
        start = clock.monotonic()
        for second in range(int(duration_s)):
            self.tick(second)
            clock.sleep(max(0.0, start + second + 1 - clock.monotonic()))
        self.finish()

    def finish(self):
        for slot in self.slots:
            slot.recall.set()
        for thread in [s.thread for s in self.slots if s.thread is not None]:
            thread.join()
        if self.failure is not None:
            raise self.failure


def main(argv=None):
    """In-cluster entry point: replay one window against the running pool, as either arm."""
    import argparse
    import asyncio

    import aiohttp

    from ..harvest.controller import HoldController
    from ..k8s.host import HostObserver
    from ..k8s.kube import Kube
    from ..k8s.ledger import LedgerDir
    from ..load import client
    from ..load.gateway import Gateway
    from ..load.schedule import read_schedule
    from ..load.slo import Slo
    from .cohort import check_start

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="the cohort's JSON config, plus slots_per_replica, margin, window_s")
    p.add_argument("--schedule", required=True, help="CSV of offset_s,context_tokens,output_tokens")
    p.add_argument("--arm", choices=["lending", "control"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    os.makedirs(a.out)  # a retry must not append to an earlier attempt's evidence
    with open(a.config) as stream:
        c = json.load(stream)
    schedule = read_schedule(a.schedule)
    kube = Kube(c["virtual_kubeconfig"], c["namespace"])
    nvml = Kube(c["virtual_kubeconfig"], c["nvml_namespace"])
    agent = [n.split("/")[1] for n in nvml.kubectl("get", "pods", "-o", "name").split() if c["nvml_pod_prefix"] in n][0]
    host = HostObserver(Kube(c["host_kubeconfig"], c["host_namespace"]), nvml, agent, c["nvml_container"])
    requests = open(f"{a.out}/requests.jsonl", "x")

    async def serve():
        timeout = aiohttp.ClientTimeout(total=900)
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
            gateway = Gateway(Slo(**c["slo"]), client.sender(session, a.seed), capacity_rps=c["capacity_rps"],
                              probe=client.http_probe, seed=a.seed,
                              sink=lambda r: requests.write(json.dumps(asdict(r)) + "\n"))  # fmt: skip
            pods = json.loads(kube.kubectl("get", "pods", "-l", "role=serving", "-o", "json"))["items"]
            ready = sum(kube.is_ready(pod["metadata"]["name"]) for pod in pods)
            check_start(a.out, {**c, "arm": a.arm, "schedule": a.schedule, "seed": a.seed}, ready)
            slots = []
            for number, pod in enumerate(sorted(pods, key=lambda x: x["metadata"]["name"])):
                kind, borrower = (WindowBackend, c["borrower"]) if a.arm == "lending" else (ScaleOnlyBackend, None)
                backend = kind(kube, gateway, LedgerDir(c["ledger_dir"]), host, slot=f"slot{number}",
                               mechanism=c["mechanism"], serving=c["serving"], borrower=borrower)  # fmt: skip
                backend.adopt(pod["metadata"]["name"])
                gateway.add(pod["metadata"]["name"], pod["status"]["podIP"])
                slots.append(Slot(backend))
            controller = HoldController(len(slots), c["margin"], c["window_s"])
            loop = LendingLoop(slots, gateway, controller, slots_per_replica=c["slots_per_replica"], out_dir=a.out)
            failure = []

            def control():
                try:
                    loop.run(schedule[-1][0])
                except Exception as error:  # noqa: BLE001 - reported after the replay ends
                    failure.append(error)

            thread = threading.Thread(target=control)
            thread.start()
            await gateway.run(schedule)
            thread.join()
            if failure:
                raise failure[0]

    asyncio.run(serve())
    requests.close()
    open(f"{a.out}/complete", "x").close()  # only a window that ran to the end without a failure counts


if __name__ == "__main__":
    main()
