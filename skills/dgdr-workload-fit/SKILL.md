---
name: dgdr-workload-fit
description: Fits a model to a user's own traffic with DGDR v1beta2 on Kubernetes - scores a serving recipe as the baseline on the user's trace, returns adapted Candidates with their delta, checks the Deployable preflight, deploys a Candidate unchanged with a Planner seeded from DGDR's simulation, and re-fits it from live traffic with the user's approval. Use when a user wants to deploy, right-size, autoscale, or re-tune a Dynamo deployment against their workload or a trace.
license: Apache-2.0
metadata:
  author: NVIDIA
  tags:
    - dynamo
    - kubernetes
    - dgdr
    - planner
    - deployment
---

# DGDR Workload Fit

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

## Purpose

Take a model, a GPU SKU, a serving recipe and the user's traffic, and produce a deployment that
meets the SLA on the fewest GPUs, scales with a Planner, and can be re-fit to live traffic. Every
step uses a tool in `examples/dgdr-planner/`; nothing needs hand-edited YAML. Background, the
search knobs and older workarounds: [`examples/dgdr-planner/AGENTS.md`](../../examples/dgdr-planner/AGENTS.md).
Symptoms, causes and fixes seen on GPUs: [`references/known-issues.md`](references/known-issues.md).

Requires a platform with DGDR v1beta2, `spec.baseline`, `spec.planner`, the cluster profile and
the Candidate `Deployable` condition (fork branch `poc/dgdr-recipe-fit`). Example environment:
`examples/dgdr-planner/env/aws-dev-02/` (vcluster on H100 with EFA; `README.md` there).

## Human gates: stop and ask the user before

- **Holding GPUs**: creating a DGD, a load test, or anything else that starts GPU pods. Say how
  many GPUs, for how long, and the GPU-hour total; tear down when the measurement is done.
- **Going over the GPU or GPU-hour budget** the user gave, or raising a quota.
- **Policy exceptions**: privileged pods, private model-cache volumes, reserved nodes, new
  cluster-scoped objects (ClusterRoles, CRDs, DaemonSets).
- **Live traffic**: changing a live deployment's replicas or routing outside the Planner, or
  replaying load against a deployment other people use.
- **Applying a re-fit**: show `refit.py diff` and get an explicit yes for that diff. A topology
  change (`--recreate`) is an outage; ask again for that.

Everything else (drafting and dry-running Requests, running searches, reading Candidates, reading
logs) you do yourself.

## Inputs to collect first

| Fact | Source |
|---|---|
| Model (public HF id) and its `rope_theta` if the recipe uses YaRN | user; the model's `config.json` |
| Recipe file (a DGD) for the model and SKU | `recipes/<model>/<backend>/...` |
| GPU SKU, GPUs per node | `kubectl get nodes -L nvidia.com/gpu.product` |
| SLA: TTFT and ITL targets (ms); GPU budget; GPU-hour budget | user |
| Trace (Dynamo `request_end` JSONL, gzip ok) or ISL/OSL/rate | user; see AGENTS.md step 1 for the format |
| Kube context and namespace; ResourceQuota and LimitRange | user; `kubectl get quota,limitrange` |

## Workflow

### 1. Trace on a PVC

Put the trace on PVC `my-traces` in the Request's namespace. aws-dev-02: `env/aws-dev-02/upload-trace.sh FILE`.

### 2. Request: recipe as baseline, search, Planner

Start from a search Request (`search.yaml`, or `env/<cluster>/search-*.yaml`): model, `hardware`
(SKU, budget), `workload.trace` on `my-traces`, `sla`. Write a Planner config JSON (PlannerConfig
fields, e.g. `env/aws-dev-02/planner.json`: SLA target, load scaling, `max_gpu_budget` no larger
than what the cluster can schedule). Then generate; never edit the output by hand:

```bash
python3 examples/dgdr-planner/baseline_request.py search.yaml <recipe.yaml> \
  --name <name> --rope-theta <theta> --planner planner.json > request.yaml
kubectl create --dry-run=server -f request.yaml && kubectl create -f request.yaml
```

Admission rejects mismatches (recipe `--model` vs `spec.model`, mixed RoPE between workers); fix
the input, not the output.

### 3. Read the result

```bash
kubectl get dgdrrun -w                       # Run <name>-<generation>; wait for Succeeded
kubectl get dgdrrun <run> -o jsonpath='{.status.baseline}'
for c in $(kubectl get dgdrrun <run> -o jsonpath='{.status.candidateRefs[*].name}'); do
  kubectl get dgdc $c -o json | jq -c '{name: .metadata.name, gpus: .status.metrics.usedGpus,
    goodput: .status.metrics.goodput_output_throughput_tok_s, delta: .status.delta,
    valid: ([.status.conditions[]? | select(.type=="Valid")][0].status),
    deployable: ([.status.conditions[]? | select(.type=="Deployable")][0] | {status, reason})}'
done
```

Pick: drop Candidates under the SLA-attainment target; rank by goodput per GPU; keep the recipe
unless the winner beats it by more than seed noise; prefer a shape the Planner can scale. Report
to the user the winner's `status.delta` against the recipe in plain words.

### 4. Preflight: deploy only `Deployable=True`

The operator re-evaluates `Deployable` every few minutes. `Unknown` lists what it could not
check; `False` names the first problem and a remedy. Remedies: table in
[`references/known-issues.md`](references/known-issues.md#preflight-reasons). Candidates are
immutable: fix the Request (or the namespace) and let a new Run emit new Candidates.

### 5. Deploy unchanged (GPU gate)

```bash
kubectl get dgdc <c> -o json | jq '{apiVersion: "nvidia.com/v1beta1", kind: "DynamoGraphDeployment",
  metadata: {name: "<dgd>", namespace: .metadata.namespace}, spec: .spec}' > dgd.json
kubectl create -f dgd.json
kubectl wait dgd/<dgd> --for=jsonpath='{.status.state}'=successful --timeout=30m
```

Check that the DGD spec still equals the Candidate spec (no edits). Then a streaming and a
non-streaming request through the frontend, and a replay of a slice of the trace from a client
Pod. Write measured TTFT/ITL/goodput next to the Candidate's simulated metrics.

### 6. Planner

The Candidate already carries the Planner (from `spec.planner`), seeded with DGDR's perf model.
Check its log: `Initialized AIS engine perf model ... source=aic readiness=ready` before any
traffic, and decision lines with Ready counts. Size expectations with the measured scale-up time
in known-issues (a new replica is minutes, not seconds).

### 7. Re-fit from live traffic (approval gate)

Needs a frontend that records traces (cluster profile `frontend` section).

```bash
python3 examples/dgdr-planner/refit.py cut <dgd> --minutes 20
python3 examples/dgdr-planner/refit.py request <dgd> search.yaml --window <dgd>-<end>.jsonl.gz \
  --name <dgd>-refit > refit.yaml && kubectl create -f refit.yaml   # wait for the Run
python3 examples/dgdr-planner/refit.py diff <dgd> <candidate>        # show this to the user
python3 examples/dgdr-planner/refit.py apply <dgd> <candidate> --approved <record.json> [--recreate]
```

`apply` refuses if the DGD or the Candidate changed since the diff. Without `--recreate` it
refuses a topology change; with it, it deletes and recreates the DGD (outage). After the rollout,
measure again as in step 5.

## Evidence

For each step keep the command, the object names, and the log line or measurement that shows the
result (Run status, Candidate delta, Deployable condition, smoke output, replay summary, Planner
log lines, the approved diff record). A claim without one is not done.
