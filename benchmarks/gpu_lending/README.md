<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# GPU lending proof of concept

Measures whether a serving pool can lend idle GPUs to a preemptible rollout
borrower and take them back in time. One GPU per pod, one node, one namespace.

## What is judged

| Test | Passes when |
|---|---|
| Recall deadline | at least 99% of triggered recalls reach the recall endpoint within 60 s |
| Recall failures | the one-sided 95% upper bound on the failure rate is at most 1% (0 failures in 299 or more) |
| Serving impact | over five paired 4-hour windows, the upper 95% bound on lost SLO attainment is at most 0.5 points |
| Harvest | productive borrower GPU-seconds are at least 30% of reserved GPU-seconds |

A test is a no-go only when its bound excludes the limit, and inconclusive when
the bound spans it. The recall endpoint is the start of the first 30 s interval
that opens with a request to the returned replica, carries more requests than
the pool could serve without it, has no failed request on that replica, and in
which both that replica and the pool reach the SLO target.

## Before you start

- A namespace with a GPU quota equal to the pool size, and a volume holding the two models.
- Dynamo Snapshot installed, with its agent running `nvidia-smi` on the node.
- ConfigMap `serving-app` with `app.py` (`k8s/serving_app.py`) and `rollout_app.py`.
- A runner pod in the namespace with this package, `kubectl`, and `aiohttp`. Run everything
  below inside it: a recall must not depend on a laptop's connection.
- A PodSnapshot of a parked serving pod (`k8s/pods.py`, `checkpoint=True`), and a pool of
  replicas restored from it, labelled `role=serving`.

The config is one JSON file: `virtual_kubeconfig`, `namespace`, `nvml_namespace`, `nvml_pod_prefix`,
`nvml_container`, `host_kubeconfig`, `host_namespace` (the same cluster twice unless the namespace is a
virtual cluster), `lengths`, `capacity_rps`, `pool_size`, `slo`, `ledger_dir`, `mechanism`, `serving`,
`borrower`; windows add `slots_per_replica`, `margin`, `window_s`.

## Steps

1. Calibrate with lending off, on the full pool and on one replica fewer:
   `python -m benchmarks.gpu_lending.runner.calibrate --config C --out cal8.jsonl --replicas 8 --rates 16,24,32,40,48,56,64`.
   Fix the SLO, the per-replica capacity (highest rate clearly above target on both pool
   sizes) and the requests in flight per replica at that rate. Record them before any lending run.
2. Prepare the windows once:
   `python -m benchmarks.gpu_lending.runner.prepare_windows TRACE.csv --out DIR --capacity-rps R --service A B`.
3. Pilot, then the confirmation cohort (300 cycles or more, same command, new directory):
   `python -m benchmarks.gpu_lending.runner.cohort --config C --out DIR --cycles N --lease-s 60 --low 6 --high 8`.
   `--low` is the load, in replicas' worth, while a GPU is lent; `--high` must need the whole
   pool. The same command with the same settings resumes an interrupted cohort.
   Injected faults (`--inject '{"3": "kill_restore"}'`) go in a separate directory.
4. For each window run both arms, each in a new directory, on the same schedule:
   `python -m benchmarks.gpu_lending.runner.windows --config C --schedule window1.csv --arm lending --out DIR`
   and `--arm control`. An interrupted window is discarded and rerun in full.
5. Build the readout from the raw files:
   `python -m benchmarks.gpu_lending.report.build --cohort DIR --pair LEND1,CTRL1 ... --ledgers LEDGERS --slo '{...}'`.

## Rules the runners enforce

- A pod is deleted only by UID, and the next pod is created only after the old one is gone
  in the namespace, gone on the node, and NVML shows its GPU idle.
- One runner per pool at a time, and a window never appends to an earlier attempt.
- A cohort stops if a slot cannot be recovered or if it finds a pod it does not track.
  Find out why before restarting: an untracked pod is holding a GPU.
