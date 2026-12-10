# Known issues and measured facts (DGDR workload fit)

<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

Seen with Qwen3-32B, vLLM 0.34 (`vllm-runtime-nightly:20261130-9f1f082`) on H100 with EFA
(dynamo-aws-dev-02) and H200 (Nebius), December 2026. "Fixed on the fork" means the branch
`poc/dgdr-recipe-fit` handles it; on other builds, apply the workaround.

## Preflight reasons

| `Deployable` reason | Meaning | Remedy |
|---|---|---|
| `PreflightPassed` (True) | every check ran and passed | deploy (GPU gate) |
| `PreflightIncomplete` (Unknown) | listed checks could not run (e.g. image registry not approved, check pod still running, GPU report stale) | wait a few minutes; if it persists, fix the cause in the message or ask the platform owner |
| `MissingReference` | a PVC, Secret or ConfigMap the pods mount is absent | create it in the namespace, or mark the reference optional |
| `ImageNotPullable` | the registry has no such tag, or the namespace's pull secrets cannot pull it | fix the image in the Request, or add a `kubernetes.io/dockerconfigjson` Secret |
| `EngineArgsInvalid` | the worker image's own parser rejects an argument (unknown flag, wrong type) | fix the args through `spec.overrides.dgd` in the Request; a new Run emits new Candidates |
| `NoNodeFitsWorker` | one worker needs more GPUs than any node has | lower TP or the budget per worker |
| `GPUsNotFreeNow` | provably not enough free, schedulable GPUs for all workers now | wait, or reduce replicas/GPUs; do not raise quota without the user |
| `NoRDMAForDisaggregatedKV` | disaggregated workers request no RDMA device | add the fabric to the cluster profile; without it KV moves over TCP |
| `SpecUnreadable` | the Candidate spec is not a JSON object | report it; regenerate the Run |

The argument check catches unknown flags and wrong types, not values vLLM rejects only when it
builds the engine (e.g. malformed JSON in `--hf-overrides`). Node affinity is not evaluated by the
GPU check.

## Deployment

| Symptom | Cause | Fix |
|---|---|---|
| `max_model_len (131072) is greater than the derived ... 40960` | Candidate kept the recipe's context but lost its RoPE override | fixed on the fork (recipe facts reach the Candidate); else append `--hf-overrides` via `spec.overrides.dgd` |
| `TypeError ... 'NoneType' and 'Tensor'` in `yarn_scaling_rope.py` | deprecated `rope_scaling` key; vLLM 0.34 loses `rope_theta` | pass `--rope-theta` to `baseline_request.py`; the fork emits `rope_parameters` with `rope_theta` |
| `Rank data buffer is overflowed` during CUDA graph capture | Candidate listed every capture size 1..max-num-seqs | fixed on the fork (no capture list) |
| `ImagePullBackOff` on `vllm-runtime:<nightly tag>` | `-nightly` repository suffix dropped | fixed on the fork; use `vllm-runtime-nightly:<tag>` |
| `CreateContainerConfigError: hf-token-secret not found` | Candidate referenced the Secret as required | fixed on the fork (optional); else create it (empty is fine with offline weights) |
| Disagg p50 TTFT 41.5 s instead of 0.42 s | no RDMA: KV over TCP | cluster profile fabric section (EFA: `vpc.amazonaws.com/efa` per GPU, `FI_PROVIDER=efa`) |
| GPU pods never Ready inside a vcluster 0.32+ | syncer resizes pods in place; the host webhook's ephemeral-storage values never match | pin vcluster 0.31.3 |
| `component topology is immutable` on a re-fit | agg to disagg (or back) cannot be patched | `refit.py apply --recreate` (outage; ask) |
| `connection refused` on the next kubectl call after `kubectl cp` or `exec` (aws-dev-02) | the local port-forward to the vcluster drops on exec streams and restarts in 2-5 s | after each exec/cp, wait for `k get --raw /readyz`; copy files with `exec -i ... -- sh -c 'cat > f'` and check an md5 |

## Planner

| Fact | Measured | What to do |
|---|---|---|
| Seeded start | `source=aic readiness=ready` at startup, before any traffic | none; if `fallback_regression`, the seed was dropped (a worker override changed the shape) |
| Scale-up time per TP4 replica (image cached, weights on FSx) | 250-280 s pending to Ready: about 80 s runtime start, 40 s weight load, 50 s torch.compile, ~70 s FlashInfer JIT build (`trtllm_mnnvl_comm`), 16 s CUDA graphs; compile and JIT caches live in `/home/dynamo/.cache` and are rebuilt by every Pod | set the cluster profile `planner.scaleUpLeadSeconds` from your own measurement |
| Step load 1x to 3x, SLA TTFT 2 s / ITL 25 ms | Planner (1 to 4 workers): 47.0% of 3x requests in SLA; static 1 worker: 0.12% | the Planner added one replica per startup; a sharp step still misses the SLA while replicas start |
| Pending replicas | counted as capacity while Pending | keep `max_gpu_budget` at or below schedulable GPUs |
| Step load 1x to 3x, 900 s (unit 14 run) | Planner (4 to 16 GPUs): 16.8% of 3x requests in SLA; same spec without Planner (8 GPUs): 3.8% | one replica per ~5 min ("Scaling in progress, observing only"); the step outruns startup |
| One ~115k-token prompt at idle | load Planner scaled 1 to 4 replicas and back to 1 within 20 s | expect it when smoke-testing long context; run that test before relying on replica counts |
| Idle scale-down (Qwen3-30B-A3B, sparse trace M, 186 requests / ~10 min, Dec 2026) | with no completed request in a tick the estimates read 0 ms; the Planner scaled 3 workers to 1 before traffic arrived, then flapped 1↔2: 67.7% in SLA vs 100% static | min_endpoint at the shape you need; compare against `STATIC=1` before relying on the Planner for sparse traffic |
| Disagg flapping (Qwen3-32B, 1P1D TP4/TP8) | each prefill scale-up reverted in ~17 s, before Ready; est TTFT swings 54 ms to 3.3 s between ticks; no Ready capacity was added on S or D; 6–12% more GPU-h than static on S (whole arms), 11.7% on D (matched replay windows) | treat a disagg Planner as a cost, not a benefit, until this is fixed |
| ModelExpress P2P weights (`--load-format modelexpress`, k8s-service metadata, LIBFABRIC) | 2nd replica weight load 40 s to 6.4 s (16.4 GB/rank in 1.4 s); pod to Ready 4m41s to 4m11s | set `MX_INSTANT_TENSOR=0` or the first replica loads ~50 s slower; needs a per-DGD Service on ports 6555+rank |

## Re-fit

| Fact | Measured |
|---|---|
| 15 min of live traffic (5,637 requests) | DGDR proposed disagg 1P TP4 + 1D TP8; simulated 5,637/5,637 in SLA vs 767 for the running agg TP4 |
| After apply (300 replayed requests) | 100% in SLA vs 74.3% before; p90 ITL 13.2 ms measured vs 13.5 ms simulated |
| Re-fit of a Planner-managed DGD (Dec 2026) | operator: `spec.components[i].replicas: Forbidden: cannot be modified directly when scaling adapter is enabled`; the diff carried the Planner's replica drift |
| Re-fit on Qwen3-32B and Qwen3-30B-A3B, traces S, D, M (Dec 2026) | the live Candidate ranked first every time; diffs were empty, Planner-config only, or (M, Qwen3-30B-A3B) Planner replica drift plus config |
