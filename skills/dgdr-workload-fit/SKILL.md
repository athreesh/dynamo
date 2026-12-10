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
logs) you do yourself. A search Run simulates on CPU; it holds no GPUs.

## Inputs to collect first

| Fact | Source |
|---|---|
| Kubeconfig, context and namespace the user approves | user (aws-dev-02: `/tmp/vc-aws.kubeconfig`, its current context, `dgdr`) |
| Model (public HF id) and its `rope_theta` if the recipe uses YaRN | user; `rope_theta` (or `rope_scaling`) in the model's `config.json` on Hugging Face (Qwen3-32B: 1000000) |
| Recipe file (a DGD) for the model and SKU | `recipes/<model>/<backend>/...`, e.g. `recipes/qwen3-32b/vllm/cloud-providers/deploy-aws-p5.48xlarge.yaml` |
| GPU SKU, GPUs per node, GPUs free now | `k get nodes -L nvidia.com/gpu.product`; free per node: ConfigMap `dynamo-system/dgdr-gpu-availability`, key `nodes.json` (if the platform has one) |
| SLA: TTFT and ITL targets (ms); GPU budget; GPU-hour budget | user |
| Trace (Dynamo `request_end` JSONL, gzip ok) or ISL/OSL/rate | user; see AGENTS.md step 1 for the format |
| ResourceQuota and LimitRange | `k get quota,limitrange` |

### 0. Bind the target once

Every command below goes to one approved kubeconfig, context and namespace, named on every call:
use only `k` (never bare `kubectl`), and pass `CTX`/`NS` to the helpers. Each shell block starts with
this preamble (a tool shell does not keep functions between calls) and `set -e`, so a failed check
ends the block before any write:

```bash
set -euo pipefail
export KUBECONFIG=<approved kubeconfig>; CTX=<approved context>; NS=<approved namespace>
k() { kubectl --context "$CTX" -n "$NS" "$@"; }
k auth can-i create dynamographdeploymentrequests.nvidia.com   # "no" or a missing context stops the block
```

`--context` on every call means the kubeconfig's current context is never used. `k create -f`
refuses a file whose `metadata.namespace` differs from `$NS`.

### 1. Trace on a PVC

Put the trace on PVC `my-traces` in `$NS`; the search file's `workload.trace.source.persistentVolumeClaim.subPath`
names the file (the examples use `my-workload.jsonl.gz`). aws-dev-02:
`VCKUBE="$KUBECONFIG" CTX="$CTX" NS="$NS" examples/dgdr-planner/env/aws-dev-02/upload-trace.sh FILE my-workload.jsonl.gz`.

### 2. Request: recipe as baseline, search, Planner

Start from a search Request (`search.yaml`, or `env/<cluster>/search-*.yaml`): model, `hardware`
(SKU, budget), `workload.trace` on `my-traces`, `sla`. Check that its `metadata.namespace`,
`spec.objective.sla` (ttftMs, itlMs) and `spec.hardware.gpu.budget` are the user's; copy and change
the copy if not. Write a Planner config JSON with PlannerConfig fields:

```json
{"optimization_target": "sla", "ttft_ms": 2000, "itl_ms": 25, "max_gpu_budget": 16,
 "enable_load_scaling": true, "enable_throughput_scaling": false, "min_endpoint": 1}
```

`ttft_ms`/`itl_ms` are the user's SLA; `max_gpu_budget` is no more than the GPUs free now (the
Planner does not check). Leave `enable_throughput_scaling` false unless Prometheus is installed.
Then generate; never edit the output by hand:

```bash
python3 examples/dgdr-planner/baseline_request.py search.yaml <recipe.yaml> \
  --name <name> --rope-theta <theta> --planner planner.json > request.yaml
k create --dry-run=server -f request.yaml && k create -f request.yaml
```

Admission rejects mismatches (recipe `--model` vs `spec.model`, mixed RoPE between workers); fix
the input, not the output.

**No recipe for the model.** `spec.baseline` is optional. Leave it out: set the model and trace in a
copy of the search file and create it with the Planner block, as `evalkit/model_check.sh request`
does without a RECIPE argument. There is then no delta to report. Do not borrow another model's
recipe as the baseline. Check the copied search file's engine overrides before you use it: the
examples pin Qwen3-32B's 131,072-token context and YaRN. Set `context_length` from the new model's
`config.json` and the trace's longest request, or drop the override.

### 3. Read the result

```bash
k get dgdrrun -w                             # Run <name>-<generation>; wait for Succeeded
k get dgdrrun <run> -o jsonpath='{.status.baseline}'
for c in $(k get dgdrrun <run> -o jsonpath='{.status.candidateRefs[*].name}'); do
  k get dgdc $c -o json | jq -c '{name: .metadata.name, gpus: .status.metrics.usedGpus,
    shape: [.spec.components[] | select(.type != "frontend" and .name != "Planner") |
      {name, type, replicas, tp: (.podTemplate.spec.containers[0].args as $a |
        $a[($a | index("--tensor-parallel-size")) + 1])}],
    goodput: .status.metrics.goodput_output_throughput_tok_s, delta: .status.delta,
    valid: ([.status.conditions[]? | select(.type=="Valid")][0].status),
    deployable: ([.status.conditions[]? | select(.type=="Deployable")][0] | {status, reason})}'
done
```

Wait for the Run to reach `Succeeded` before ranking: Candidates are published provisionally and
can disappear while it runs. Rank on the unrounded metrics, and read SLA attainment as
`goodput_completed_requests / completed_requests` (`evalkit/pick.sh` floors both for display, so
check close calls by hand). Pick, in order: (1) drop Candidates under the user's SLA-attainment target (ask; 99% if they have
none); (2) rank by goodput per GPU; (3) treat gaps under ~2% as a tie (seed noise); (4) break a tie
by preferring a shape the Planner can scale in small steps within `max_gpu_budget` (agg TP4×2
over TP8×1). The recipe itself is only `status.baseline`, not a deployable Candidate: if it wins,
say so and deploy the Candidate closest to it. Report the winner's `status.delta` against the
recipe in plain words; across agg and disagg the delta lists keys present on one side only
(`prefill_tp` vs `tp`), so describe the shape change rather than reading key by key.

### 4. Preflight: deploy only `Deployable=True`

The operator re-evaluates `Deployable` every few minutes. `Unknown` lists what it could not
check; `False` names the first problem and a remedy. Remedies: table in
[`references/known-issues.md`](references/known-issues.md#preflight-reasons). Candidates are
immutable: fix the Request (or the namespace) and let a new Run emit new Candidates.

### 5. Deploy unchanged (GPU gate)

```bash
k get dgdc <c> -o json | jq '{apiVersion: "nvidia.com/v1beta1", kind: "DynamoGraphDeployment",
  metadata: {name: "<dgd>", namespace: .metadata.namespace}, spec: .spec}' > dgd.json
k create --dry-run=server -f dgd.json && k create -f dgd.json
k wait dgd/<dgd> --for=jsonpath='{.status.state}'=successful --timeout=30m
```

Prove "unchanged" on what you sent: `diff <(jq -S .spec dgd.json) <(k get dgdc <c> -o json | jq -S .spec)`
exits 0. Do not expect the live spec to stay equal: the Planner writes `replicas` of the workers
it scales, often within seconds of Ready; compare the live spec ignoring those `replicas`.
Then a streaming and a non-streaming request through the frontend, and a replay of a slice of the
trace from a client Pod. Write measured TTFT/ITL/goodput next to the Candidate's simulated metrics.
Commands for that: `examples/dgdr-planner/evalkit/` (`README.md`; `smoke.py`, `replay.py`,
`phases.py`, `monitor.sh` and `gpuhours.py`). The kit names its client Pod `e2e-client`; rename it if the
user gave you a name prefix. Its synthetic prompt text can retokenize up to ~2% longer than the
trace, so clip the trace below the context limit with that margin.

**GPU-hour guard.** `monitor.sh` only samples (every 15 s); it does not stop anything. Integrate its
samples during the run (`gpuhours.py`) and start teardown *below* the user's GPU-hour budget, with
headroom for one polling interval and for Pod deletion (Pods can hold GPUs for 20 s or more after
the delete): stop at budget − G × (poll_s + 60) / 3600 GPU-h, where G is the most GPUs the
deployment can hold at once (the Planner's `max_gpu_budget`, not the GPUs in use now). Example: a
4 GPU-h budget with up to 8 GPUs and a 15 s poll stops at about 3.83 GPU-h. A 15-minute replay on 8 GPUs is
2 GPU-h before startup time.
Select this DGD's Pods with `nvidia.com/dynamo-graph-deployment-name=<dgd>`; component names
change across a re-fit (`worker` becomes `prefill`/`decode`), and an agg worker is labelled
`dynamo-component-type=decode`. Stop background helpers by saved PID: `pkill -f <pattern>`
also matches the shell that runs it.

### 6. Planner

The Candidate already carries the Planner (from `spec.planner`), seeded with DGDR's perf model.
Check its log: `Initialized AIS engine perf model ... source=aic readiness=ready` before any
traffic, and decision lines with Ready counts. Size expectations with the measured scale-up time
in known-issues (a new replica is minutes, not seconds). Watch for two failure modes (known-issues,
Planner): it scales down at idle, before traffic arrives, and it can revert a scale-up before the
new replica is Ready. On sparse traffic the first one can drop the SLA badly; compare against the
same Candidate without the Planner (`STATIC=1`) before you claim it helps.

### 7. Re-fit from live traffic (approval gate)

Needs a frontend that records traces (cluster profile `frontend` section).

```bash
R="python3 examples/dgdr-planner/refit.py --context $CTX -n $NS"
$R cut <dgd> --minutes 20
$R request <dgd> search.yaml --window <dgd>-<end>.jsonl.gz \
  --name <dgd>-refit > refit.yaml && k create -f refit.yaml   # wait for the Run
$R diff <dgd> <candidate>        # show this to the user
$R apply <dgd> <candidate> --approved <record.json> [--recreate]
```

A component removed or added in the diff (e.g. `- name: worker`, `+ name: decode`; the stderr
summary lists only components with replicas) means a topology change: say it needs `--recreate`
and is an outage when you ask for approval, with the GPU count before and after.

`apply` refuses if the DGD or the Candidate changed since the diff, and a Planner scale changes the
DGD: keep traffic off it while the user decides, and tell them it holds its GPUs meanwhile. The
re-fit baseline is the live spec, including the replicas the Planner had when you ran `request`.
Without `--recreate` apply refuses a topology change; with it, it deletes and recreates the DGD
(outage). After the rollout, measure again as in step 5.

- The window: `cut --minutes` takes the most recent traffic, warm-up included. Cut a window that
  covers the load you want to fit.
- An empty diff is a result: the live shape is already the best eligible point. `apply` then
  reports success with no change.
- Under a scaling adapter (the Planner owns the workers), the operator rejects a diff that writes
  worker `replicas` ("cannot be modified directly when scaling adapter is enabled"). `refit.py apply`
  replaces the whole spec and has no path around this yet (`--recreate` only handles "topology is
  immutable"). Leave the deployment unchanged, tell the user, and treat any other rollout as a
  separate change that needs its own approval.
- After an apply, check readiness on the current `metadata.generation` and the Ready condition,
  with no terminating Pods. A state-only check can still see the previous generation.
- `refit.py cut` names its helper Pods itself; rename them if the user gave you a name prefix.

### 8. Tear down

When the measurements are done: delete the DGD, the Requests and the client Pod, wait until no
Pod of the DGD remains, and record the GPU-hours from `monitor.tsv` (`evalkit/model_check.sh down`
does this for the DGD, but it can print "no pods" after a failed read, so check again yourself).
Then list what is left in the namespace with a read that succeeds, and say it.

## Evidence

For each step keep the command, the object names, and the log line or measurement that shows the
result (Run status, Candidate delta, Deployable condition, smoke output, replay summary, Planner
log lines, the approved diff record). A claim without one is not done.
