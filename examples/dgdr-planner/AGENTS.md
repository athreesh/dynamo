# AGENTS.md: fit a model to a workload with DGDR v1beta2 and keep it tuned with Planner

This guide is for an agent (or a person) that has to take a model, a GPU SKU, and a workload, and
produce a deployment that starts, meets the SLA on the fewest GPUs, and keeps improving. It uses
only what ships today: DGDR v1beta2 search, a Candidate exported to a DGD, the Planner, and Planner
live retune. Each step says what to check before moving on.

Tested against nightly operator `20261130-9f1f082` with Qwen3-32B, vLLM and H200 (simulation only,
on CPU). The steps marked **unverified on GPUs** have not run on a cluster with GPUs.

## The loop

```
 trace ──► 1 baseline (recipe pinned) ─┐
                                       ├─► 3 compare ─► 4 deploy + Planner ─► 5 live retune (router + Planner, every T)
 trace ──► 2 search (engine free)  ────┘                                         │
   ▲                                                                              │ recorded windows
   └──────────── 6 re-fit the engine on recent windows (weekly or on drift) ◄────┘
```

- **Planner** scales replicas minute by minute.
- **Live retune** tunes the router and the Planner's own settings every few hours, from recorded
  traffic. It never changes the engine.
- **Engine changes** (parallelism, mode, batch limits, a new engine version) come only from a new
  DGDR search (step 6). You run that one; nothing triggers it automatically.

## 0. Gather the facts first

| Fact | Where it comes from | Why it matters |
|---|---|---|
| Model id (public Hugging Face id) | user | Run Jobs have no HF token |
| GPU SKU string (e.g. `h200_sxm`) and GPUs per node | `kubectl get nodes -L nvidia.com/gpu.product` | goes into `spec.hardware` |
| GPU budget for the search | user | upper bound for each Candidate |
| SLA: TTFT and ITL targets, ms | user | the search and the Planner both use them |
| Workload: a trace, or ISL/OSL/rate | user | a trace is better: requirements alone understated p90 ITL by 15% in our test |
| Recipe for (model, SKU), if any | `recipes/<model>/<backend>/` | baseline and deployment settings |
| Model context and RoPE overrides used by the recipe | recipe `HF_OVERRIDES`, `--max-model-len` | must survive into the deployment, in the format the runtime accepts (step 5) |
| Namespace ResourceQuota and LimitRange | `kubectl get quota,limitrange` | Run Jobs need a LimitRange; quota decides how many Runs fit at once |

## 1. Put the trace where DGDR can read it

DGDR reads exactly one format, `Dynamo`: one JSON object per line (gzip allowed), one record per
finished request:

```json
{"schema": "dynamo.request.trace.v1", "event_type": "request_end", "event_time_unix_ms": 1796200002000,
 "request": {"request_id": "s1-t0", "request_received_ms": 1796200000000, "output_tokens": 283,
  "replay": {"trace_block_size": 64, "input_length": 8768, "input_sequence_hashes": [1, 2, 3]}}}
```

- **Prefix sharing:** `input_sequence_hashes` holds one hash per `trace_block_size` tokens. Equal
  prefixes must share hashes, or prefix caching is invisible to the simulator.
- **Recording one:** a running Dynamo frontend records this format with `DYN_REQUEST_TRACE=1`
  and `DYN_REQUEST_TRACE_RECORDS=request_end` (live retune turns this on for you).
- **Mooncake traces:** convert with [`mooncake_to_dynamo.py`](mooncake_to_dynamo.py)
  (`python mooncake_to_dynamo.py in.jsonl my-workload.jsonl.gz --block-size 512`).
- **No trace yet:** [`make_trace.py`](make_trace.py) writes a synthetic agentic trace with a
  shared system prompt and multi-turn sessions; edit the rates and lengths to match yours.

Upload: a PVC in the Request's namespace, a short-lived pod to copy into it, then delete the pod.

```bash
kubectl apply -f - <<'EOF'
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: my-traces}
spec: {accessModes: [ReadWriteOnce], resources: {requests: {storage: 1Gi}}}
---
apiVersion: v1
kind: Pod
metadata: {name: trace-loader}
spec:
  securityContext: {runAsUser: 1000, fsGroup: 65532}
  containers: [{name: c, image: busybox, command: [sleep, "3600"], volumeMounts: [{name: t, mountPath: /t}]}]
  volumes: [{name: t, persistentVolumeClaim: {claimName: my-traces}}]
EOF
kubectl wait --for=condition=Ready pod/trace-loader
kubectl cp my-workload.jsonl.gz trace-loader:/t/my-workload.jsonl.gz
kubectl delete pod trace-loader
```

Check: the file is complete and never changes after a Request references it.

## 2. Baseline: score the recipe on your traffic

Pin the recipe's engine through `spec.aisim.inputOverrides` (an RFC 7386 merge patch on the
simulator input), with `max_trials: 1`. Translate the recipe's values one for one:

| Recipe | `inputOverrides.engine` |
|---|---|
| disaggregated workers | `mode: disaggregated`, `workers.aggregated: {$null: true}` |
| `--tensor-parallel-size N`, replicas R | `workers.<role>.parallelism.preset: [{tensor: N, pipeline: 1, attention_data: 1, moe_tensor: 1, moe_expert: 1, replicas: R}]` |
| `--max-num-seqs`, `--max-num-batched-tokens` | `workers.<role>.scheduler.{max_sequences, max_batched_tokens}` |
| `--block-size`, `--enable/no-enable-prefix-caching` | `workers.<role>.kv_cache.{block_size, prefix_caching}` |
| `--max-model-len` | `engine.context_length` |

Example: [`baseline-recipe.yaml`](baseline-recipe.yaml) (Qwen3-32B Nebius recipe, 1P1D TP4).

Rules that cost us failed runs:
- **Write `{$null: true}`, never `null`.** Client-side `kubectl apply` strips plain nulls, and the
  Run fails with "disaggregated mode rejects aggregated workers".
- **Pin the scheduler values too.** If you leave them out, the search varies them, and you are no
  longer scoring the recipe.
- **Match `context_length`** to the recipe's `--max-model-len`, or the comparison is unfair.

## 3. Search: let the engine move

Same Request without `engine` overrides. Use [`search.yaml`](search.yaml).

- **Budget and trials:** set `hardware.gpu.budget` at or above the recipe's GPU count.
  Use `optimizer.max_trials` 24–48. Random search: run 2–3 seeds (`optimizer.seed`) before
  trusting a gap under 30%.
- **Narrowing the search:** use `replicas: {choices: [...]}` with `preset: false`. Never use a list
  of per-role `preset` entries. Presets are multiplied across roles and are not filtered by budget,
  so one over-budget combination fails the whole Run.
- **Running several Runs:** each Run is a Job. Under a tight ResourceQuota, Runs queue one at a time,
  so plan for wall-clock time.

Monitor:

```bash
kubectl get dgdr,dgdrrun -w
RUN=$(kubectl get dgdr my-search -o jsonpath='{.status.activeRunRef.name}')   # read while it runs;
# after it ends, Runs are named <request>-<generation>: kubectl get dgdrrun
kubectl wait --for=condition=Completed dgdrrun/$RUN --timeout=60m
```

## 4. Compare and pick

```bash
for c in $(kubectl get dgdrrun $RUN -o jsonpath='{.status.candidateRefs[*].name}'); do
  kubectl get dgdc $c -o json | jq -c '{name: .metadata.name, p: .status.parameters,
    gpus: .status.metrics.usedGpus, goodput: .status.metrics.goodput_output_throughput_tok_s,
    ok: .status.metrics.goodput_completed_requests, n: .status.metrics.completed_requests,
    ttft90: .status.metrics.p90_ttft_ms, itl90: .status.metrics.p90_itl_ms,
    valid: ([.status.conditions[]? | select(.type=="Valid")][0].status)}'
done
```

Decision rule:
1. Drop any Candidate whose SLA attainment (`ok / n`) is under your target (e.g. 99%).
2. Rank the rest by goodput per GPU (`goodput / gpus`).
3. Keep the recipe unless the winner beats it by more than the seed-to-seed noise.
4. Check the winner at your peak rate too (`workload.trace.replay.arrivalSpeedupRatio`, or a
   peak window). In our test the recipe was 2× over-provisioned at the average rate, but beat
   search by 48% at 4× load. The shape that is right at the average can be wrong at the peak.
   Planner covers that gap only if the shape can scale.

**Planner in the loop during search (`inputOverrides.planner`): treat it as unreliable.** Today:
- the predict-docs key `target` is rejected (use `policy`, `max_num_gpus`, `min_workers`);
- independent knobs need `scaling_policy: {preset: false}`;
- co-tuning Planner intervals timed out on 2 CPUs;
- in two of three runs no Planner metric was published.

If you use it anyway, accept the result only when the Candidate reports `planner_total_ticks`.
Otherwise judge Planner on the deployment (step 5).

## 5. Deploy, with the recipe's deployment settings and a Planner

Export the winner (`Valid=True` only proves the API accepts it; it does not prove the deployment starts):

```bash
C=<winning dgdc>
kubectl get dgdc $C -o json | jq -e 'if any(.status.conditions[]?; .type=="Valid" and .status=="True")
  then {apiVersion: "nvidia.com/v1beta1", kind: "DynamoGraphDeployment",
        metadata: {name: "my-model"}, spec: .spec} else error("not Valid") end' > my-model.yaml
```

The generated DGD **does not carry the recipe's deployment settings**. Before you create it, copy
them from the recipe into `my-model.yaml` (or into `spec.overrides.dgd` on the Request, keyed by the
generated component names, so every Candidate carries them).

**Will not start without these:**
- **Model facts:** RoPE/YaRN overrides whenever `--max-model-len` exceeds the model's native
  context. Qwen3-32B is natively 40,960; the generated DGD keeps `--max-model-len 131072` and drops
  the override, and vLLM refuses to start ("User-specified max_model_len (131072) is greater than
  the derived max_model_len"). Verified on H200 with the 20261130 nightly (vLLM 0.34).
  **Do not copy the recipe's override as is**: it uses the deprecated `rope_scaling` key, written
  for the runtime the recipe pins, and on vLLM 0.34 it crashes during model init
  (`TypeError: ... 'NoneType' and 'Tensor'`, because `rope_theta` is lost). On vLLM 0.34 this works,
  and served a 122k-token prompt correctly:
  `--hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000},"max_position_embeddings":131072}'`.
  Check the override against the runtime image the Candidate uses, not the recipe's.
- **Image:** check that the image tag exists in the repository the operator wrote. Nightly tags
  live in `*-nightly` repositories; the nightly operator writes the stable repository name.
  This is fixed on branch `poc/dgdr-recipe-fit`.

**Starts, but slow or fragile:**
- **Interconnect** from the cloud overlay, e.g. Nebius IB: `rdma/ib` resource, `/dev/infiniband`
  mount, NCCL/UCX env.
- **Model cache:** PVC plus `HF_HOME`. Without it, every pod downloads the weights (about 65 GB for
  Qwen3-32B).
- **`/dev/shm`** volume, `--async-scheduling`, Prometheus annotations, GPU tolerations if your
  nodes are tainted.

Then add a Planner component (the generated DGD has none):

```yaml
  - name: Planner
    type: planner
    replicas: 1
    podTemplate:
      spec:
        containers:
        - name: main
          image: nvcr.io/nvidia/ai-dynamo/dynamo-planner:<operator version>
          command: [python3, -m, dynamo.planner]
          args: [--config, '{"environment": "kubernetes", "backend": "vllm", "mode": "disagg",
            "optimization_target": "sla", "ttft_ms": 2000, "itl_ms": 25, "max_gpu_budget": 16,
            "enable_load_scaling": true, "enable_throughput_scaling": true,
            "throughput_adjustment_interval_seconds": 60, "load_adjustment_interval_seconds": 5}']
```

- **Prometheus:** `optimization_target: sla` reads live TTFT/ITL from Prometheus; install it first.
- **`mode`:** must match the winner, `agg` or `disagg`.
- **`max_gpu_budget`:** sets the ceiling the Planner may scale to.

Create the DGD and check (**unverified on GPUs**):

```bash
kubectl create -f my-model.yaml
kubectl wait dgd/my-model --for=jsonpath='{.status.state}'=successful --timeout=30m
```

After it starts, send a streaming and a non-streaming request. Then replay a slice of the trace,
and compare the measured TTFT/ITL and throughput with the Candidate's metrics. Record the gap: it
tells you how far to trust step 4 next time.

## 6. Make it self-improving

### 6a. Live retune: router and Planner settings, every `T` (experimental, dev clusters)

Turn on `retune` on the Planner component, and give it a ReadWriteMany trace claim. The operator
then makes the frontend record `request_end` traces under `/trace/segments/<dgd>/`.

Every `retune.interval_seconds` the Planner:
1. cuts the last window to `/trace/windows/<dgd>/<end>-<digest>.jsonl.gz`;
2. creates DGDR v1beta2 Requests that replay it with the engine pinned (`retune.dgdr.engine`,
   all scalars, no `replicas`);
3. applies the winning router and Planner settings, only if they beat the current ones by
   `min_improvement_percentage`.

Start with `advisory: true`. Decisions are then recorded but not applied. Switch to active once
the advisory picks look right.

What to set:
- `retune.dgdr.engine`: the step-3 winner's engine, written as scalars.
- `retune.router`: pin the router to its startup values if you only want Planner tuning.
- `retune.planner`: the Planner settings to search, e.g.
  `scaling_policy: {preset: [hybrid_180_5, hybrid_600_5]}`.

Budget each sweep with the time formula in the live-retune guide.

Full contract: `docs/.../auto-deployment/planner-live-retune.md`. It needs: one frontend, one
Planner replica, a NetworkPolicy on admin port 8002 (unauthenticated), and a public model id.

### 6b. Engine re-fit: on drift, or after an engine release

Live retune never changes parallelism, mode, batch limits or engine version. To move those:

1. Pick the most recent windows from `/trace/windows/<dgd>/` on the same claim, including one peak
   window.
2. Run steps 2–4 with `workload.trace.source.persistentVolumeClaim.subPath` pointing at them,
   with the current deployment pinned as the baseline instead of the recipe.
3. Promote only if the winner beats the current shape on every chosen window by more than the
   noise, and the step-5 measured gap is small. Then roll the new DGD out, and keep the Planner and
   retune settings.

Re-fit triggers:
- p90 ISL or the request rate moved more than about 30% from the last fit;
- SLA attainment dropped while the Planner was at `max_gpu_budget`;
- a new engine or simulator release (re-score the current shape first: the performance model
  may have changed, not your traffic).

## Gotchas index

| Symptom | Cause | Fix |
|---|---|---|
| "disaggregated mode rejects aggregated workers" | kubectl stripped `aggregated: null` | `{$null: true}` |
| Whole Run fails, a candidate over budget | per-role `preset` lists are multiplied | `preset: false` + `replicas: {choices}` |
| `planner.target` rejected | recommend uses `PlannerRecommendationConfig` (`extra=forbid`) | `policy`, `max_num_gpus`, `min_workers` |
| "uses the default preset and cannot be combined with independent knobs" | Planner preset interlock | add `<group>: {preset: false}` |
| Run exit 124 | sweeper timeout | fewer trials or Planner knobs, raise `candidate_timeout_seconds` |
| Run Job pending | ResourceQuota or missing LimitRange | check `kubectl describe quota` and LimitRange |
| Candidate image pull fails | nightly repository suffix dropped | fix the image or use `poc/dgdr-recipe-fit` |
| vLLM rejects `max_model_len` | RoPE overrides not carried | step 5 |
| `TypeError: ... 'NoneType' and 'Tensor'` in `yarn_scaling_rope.py` | recipe's `rope_scaling` override on a newer vLLM | use `rope_parameters` with `rope_theta` (step 5) |
| Candidate shows no Planner metrics | Planner-in-the-loop published nothing | judge Planner on the deployment |

## What should get easier (tracked in the workload-fit design)

- Recipe matched automatically and evaluated as a baseline.
- Recipe deployment settings and model facts kept in the generated DGD.
- A Planner component in the output.
- A `Deployable` preflight.
- Mooncake traces accepted.
- A Planner timeline on every Candidate.
- An engine re-fit proposed by live retune instead of run by hand.

Each of these removes a step from this guide.
