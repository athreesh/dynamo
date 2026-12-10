# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Lending-off calibration: open-loop rate steps on a fixed number of replicas.

Writes one JSON line per measured request, so any SLO can be applied later.
"""

import argparse
import asyncio
import itertools
import json
import time
from dataclasses import asdict


def main(argv=None):
    import aiohttp

    from ..k8s.kube import Kube
    from ..load import client
    from ..load.gateway import Gateway
    from ..load.schedule import RateBlock, read_lengths
    from ..load.slo import Slo, attainment

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, help="the cohort's JSON config")
    p.add_argument("--out", required=True, help="JSONL file, created; must not exist")
    p.add_argument("--replicas", type=int, required=True)
    p.add_argument("--rates", required=True, help="pool req/s per step, comma separated")
    p.add_argument("--step-s", type=float, default=240.0)
    p.add_argument("--warm-s", type=float, default=30.0, help="start of each step left out of the result")
    a = p.parse_args(argv)
    with open(a.config) as stream:
        c = json.load(stream)
    kube, slo = Kube(c["virtual_kubeconfig"], c["namespace"]), Slo(**c["slo"])
    pods = json.loads(kube.kubectl("get", "pods", "-l", "role=serving", "-o", "json"))["items"]
    targets = sorted((pod["metadata"]["name"], pod["status"]["podIP"]) for pod in pods)[: a.replicas]
    if len(targets) != a.replicas or not all(kube.is_ready(name) for name, _ in targets):
        raise RuntimeError(f"need {a.replicas} ready serving replicas")
    lengths, _ = read_lengths(c["lengths"])

    async def steps(out):
        timeout = aiohttp.ClientTimeout(total=900)
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
            for number, rate in enumerate(float(x) for x in a.rates.split(",")):
                gateway = Gateway(slo, client.sender(session, number), capacity_rps=1.0, probe=None, seed=number)
                for name, ip in targets:
                    gateway.add(name, ip)
                start = time.monotonic()
                block = RateBlock(lengths, rate, seed=100 + number)
                await gateway.run(itertools.takewhile(lambda arrival: arrival[0] < a.step_s, block))
                measured = [r for r in gateway.requests if r.send_s - start >= a.warm_s]
                for r in measured:
                    out.write(json.dumps({"rate": rate, "replicas": a.replicas, **asdict(r)}) + "\n")
                out.flush()
                print(json.dumps({"rate": rate, "requests": len(measured), "attainment": attainment(measured, slo)}))
                await asyncio.sleep(15)  # let the pool empty before the next step

    with open(a.out, "x") as out:
        asyncio.run(steps(out))


if __name__ == "__main__":
    main()
