# AGENTS.md: fit a model to a workload with DGDR v1beta2 and keep it tuned with Planner

This guide is for an agent (or a person) that has to take a model, a GPU SKU, and a workload, and
produce a deployment that starts, meets the SLA on the fewest GPUs, and keeps improving. It uses
only what ships today: DGDR v1beta2 search, a Candidate exported to a DGD, the Planner, and Planner
live retune. Each step says what to check before moving on.

Tested against nightly operator `20261130-9f1f082` with Qwen3-32B, vLLM and H200 (simulation only,
on CPU). The steps marked **unverified on GPUs** have not run on a cluster with GPUs.

Agents: the step-by-step flow, human gates and known issues on GPUs are in the
[`dgdr-workload-fit`](../../skills/dgdr-workload-fit/SKILL.md) skill; this file keeps the background and the search knobs.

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

## Ask the user first (agents)

Do these yourself: draft and server-side dry-run Requests, run searches, read Candidates, export,
check args with the runtime's parser, match worker logs against the table in step 5. Stop and ask
before any of these:
- raising GPU quota, or starting anything that holds GPUs;
- policy exceptions: private model-cache volumes, `privileged` pods, reserved nodes;
- going over the GPU-hour budget you were given;
- changing a live deployment's traffic or replicas outside the Planner.

After a deploy, write the measured TTFT/ITL/goodput next to the Candidate's simulated values
(step 5); that is how the next search learns how far to trust the simulator.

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
   peak window). In our test the recipe was 2× over-provisioned at the average rate (confirmed on H200: agg TP4×1
   met the SLA on 4 GPUs), while at 4× load agg TP4×1 collapsed and the recipe held 51% SLA. The shape that is right at the average can be wrong at the peak.
   Planner covers that gap only if the shape can scale.
5. Do not trust simulated SLA attainment near saturation. On H200 the simulator matched the 1×
   replay closely (goodput exact, p90 ITL within 8%) but predicted 100% SLA for the recipe at 4×
   where the GPUs delivered 51% (decode KV cache at 99.7%). Replay your peak window on GPUs before
   choosing a fixed shape for it, or let Planner add replicas.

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

The generated DGD **does not carry the recipe's deployment settings**. On the 20261130 nightly
(vLLM 0.34) the disaggregated Qwen3-32B Candidate (1P1D TP4, 131k context) did not start as
emitted; the aggregated TP4×1 Candidate (40,960 context) did.

Put the model fixes on the Request, not in each exported file: `spec.overrides.dgd` with
`$patch: {args: append}` adds args to every Candidate's workers, and vLLM keeps the last
occurrence of a repeated flag. [`long-context-recipe.yaml`](long-context-recipe.yaml) carries the
RoPE override and a sane capture-size list this way; its Candidate is `Valid=True` with both.
Overrides name existing components, so pin one mode per Request (`prefill` + `decode`, or `worker`).
Deployment settings that differ by cluster (interconnect, model source) can go there too, or in
`my-model.yaml`.

What we hit deploying the Qwen3-32B Candidates through the operator on Nebius H200 (evidence:
`gpu-proof/REPORT.md` in the replication notes). Each fix below is what made the next step work,
not a full certification:

| Symptom (worker log) | Cause | Fix |
|---|---|---|
| `User-specified max_model_len (131072) is greater than the derived max_model_len (... 40960 ...)` | Candidate keeps the recipe's context length but drops its RoPE overrides | append `--hf-overrides` (format below) through `spec.overrides.dgd`, or lower `--max-model-len` to the model's native length |
| `TypeError: unsupported operand type(s) for ** or pow(): 'NoneType' and 'Tensor'` in `yarn_scaling_rope.py` | recipe's override uses the deprecated `rope_scaling` key; vLLM 0.34 loses `rope_theta` | `{"rope_parameters":{"rope_type":"yarn","factor":4.0,"original_max_position_embeddings":32768,"rope_theta":1000000},"max_position_embeddings":131072}` |
| `RuntimeError: Rank data buffer is overflowed by 53921` while capturing CUDA graphs (TP4 decode) | Candidate passes `--cudagraph-capture-sizes` with every integer 1..`max-num-seqs` (512 sizes) | remove `--cudagraph-capture-sizes`, or append vLLM's default list (`1 2 4 8 16 ... 248 256 272 ... 512`) through `spec.overrides.dgd` |
| `ImagePullBackOff` on `vllm-runtime:<nightly tag>` | nightly `-nightly` repository suffix dropped | use `vllm-runtime-nightly:<tag>` (fix: ai-dynamo/dynamo#19991) |
| `Free memory on device cuda:3 (9.65/139.84 GiB) ... less than desired GPU memory utilization` | recipe workers run `privileged: true`, see all 8 GPUs, and both pick devices 0-3 when they share a node | drop `privileged`, keep `IPC_LOCK`; `rdma/ib` comes from the device plugin |
| `nixlNoTelemetryError: NIXL_ERR_NO_TELEMETRY`, then "Failing 1 request(s) due to KV load failure" | recipe enables NIXL Prometheus telemetry on one fixed port per worker; with TP>1 the other ranks cannot bind it ("could not be bound") and their transfers fail | remove the `NIXL_TELEMETRY_*` variables (what we measured with), or give each rank its own port |

Standalone `vllm serve` on the same image isolated the first two rows (context validation and the
RoPE override format). The capture-size overflow showed up only through the operator, in the
generated decode worker (512 sizes). With both model fixes applied and the capture-size lists
removed, the generated disaggregated DGD started through the operator, passed a 20-request
streaming smoke test from the trace, and answered one 122,625-token prompt through the frontend. It
was not load-tested; the replay measurements above used the adapted recipe and the aggregated
Candidate. Re-check all of these on the runtime image your Candidate actually uses;
recipes pin older runtimes.

**Starts, but slow or fragile without these:**
- **Interconnect** from the cloud overlay, e.g. Nebius IB: `rdma/ib` resource, `/dev/infiniband`
  mount, NCCL/UCX env.
- **Model source** (see below). Without one, every pod downloads the weights (61 GB for Qwen3-32B),
  and anonymous downloads from a shared cluster egress get HTTP 429.
- **`/dev/shm`** volume, `--async-scheduling`, Prometheus annotations, GPU tolerations if your
  nodes are tainted, explicit CPU/memory if the namespace has a small default LimitRange.

### Model sources

Pick one per cluster; DGDR does not choose it for you today.

- **Platform shared cache.** Some clusters provide a `shared-model-cache` claim in every namespace
  and block private cache PVCs by policy. Mount it read-only and set `HF_HOME` to its root
  (Hugging Face layout under `hub/`) and `HF_HUB_OFFLINE=1`. It is not reachable from inside a
  vcluster whose PersistentVolumes are not synced.
- **Your own volume.** A PVC with the snapshot under `hub/` (RWX across nodes; RWO only if all
  workers share a node), mounted at `HF_HOME`. The first load from a network block disk was slow
  (18 minutes for 61 GB with two readers); reloads on the same node took 4.5 s from page cache.
- **ModelExpress.** Run a ModelExpress server and let workers fetch through it; the runtime logs
  "Cannot connect to ModelExpress server ... Using direct download" when none is configured.
- **Hugging Face with a token.** Put a real token in `hf-token-secret` (the Candidate already
  references it). A placeholder token does not help: it gets 401, and anonymous requests from a
  shared egress get 429.

Then add a Planner. On this fork, `spec.planner` (`baseline_request.py --planner`) puts it in every
Candidate, so the Candidate deploys with autoscaling as is (see `skills/dgdr-workload-fit`). On a
platform without `spec.planner`, `spec.overrides.dgd` cannot add a component, so add it when you
export. [`candidate_to_dgd.py`](candidate_to_dgd.py) does what
v1beta1 DGDR did: a `Planner` component reading its config from a ConfigMap, and
`scalingAdapter: {}` on the workers it scales (on v1beta1 the empty object is the opt-in; without
it the Planner cannot change replicas). It fills `environment`, `backend`, `mode`, `model_name`
and `namespace` from the Candidate; you give the SLA and budget:

```bash
cat > planner.json <<'JSON'
{"optimization_target": "sla", "ttft_ms": 3000, "itl_ms": 40, "max_gpu_budget": 16,
 "enable_load_scaling": true, "enable_throughput_scaling": true,
 "throughput_adjustment_interval_seconds": 60, "load_adjustment_interval_seconds": 5}
JSON
kubectl get dgdc $C -o json > cand.json
python3 candidate_to_dgd.py cand.json --name my-model --planner planner.json > my-model.yaml
```

- **Prometheus:** throughput scaling reads live TTFT/ITL from Prometheus; install it first. Without it, set
  `enable_throughput_scaling: false`: load scaling reads per-step metrics (FPM) straight from the workers
  and works on its own (Prometheus warnings in the Planner log are then harmless).
- **`max_gpu_budget`:** sets the ceiling the Planner may scale to. It does not check free GPUs: set it to
  what the cluster can actually schedule. The Planner counts a replica it asked for as capacity even
  while that pod is Pending, and holds (seen on H200 for 5–8 minutes at 100× over SLA).
- **Cold start:** the exported Planner gets no perf data from DGDR (`source=fallback_regression`); it
  needs a few live samples (~40 s under load) before its first decision. A new replica takes as long
  as a model load (18 min from a block volume on H200), so the weight source decides whether
  scaling helps a burst at all.
- **Image:** derived from the runtime image (`vllm-runtime` becomes `dynamo-planner`, same tag);
  fix the runtime image first if it lost its `-nightly` suffix, or pass `--image`.
- **Checked on H200 (2026-12-03, TP2 variants):** the Planner starts in the vcluster with no extra
  RBAC, reads FPM, and scales disagg prefill/decode and agg workers through the operator
  (load scaling only). Details: thread storage `planner-run/REPORT.md`.

Create the DGD and check:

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
   [`refit.py`](refit.py) does this for one window on a deployment whose frontend records
   traces (cluster profile `frontend` section): `cut` copies the window onto `my-traces`,
   `request` writes the Request with the running DGD as `spec.baseline`, `diff` shows what a
   Candidate would change and saves what was reviewed, and `apply --approved <record>` rolls it
   out only if neither the DGD nor the Candidate changed since that diff.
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
| `unknown field "spec.components[N].scalingAdapter.enabled"` | `enabled` is the v1alpha1 field; v1beta1 opts in with `scalingAdapter: {}` | use `{}` |
| Every Candidate `Valid=False` after adding overrides | the override names a component this mode does not generate (the `overrides.dgd` API requires existing components) | one mode per Request |
| Worker crashes at startup | see the table in step 5 | step 5 |
| Planner holds at "current=2" while load climbs | the replica it added is Pending (no free GPUs); it counts it anyway | budget ≤ schedulable GPUs; watch for Pending pods |
| Agg Planner logs `insufficient data (n/5)` | no pre-deployment perf data; learning from live FPM | wait ~40 s under load |
| Pods `CreateContainerConfigError`: `hf-token-secret` not found | the Candidate references it | create it (empty is fine with offline weights) |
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
