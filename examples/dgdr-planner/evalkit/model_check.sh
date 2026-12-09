#!/usr/bin/env bash
# Evaluation only: one model's GPU check, step by step. Every step writes into OUT and can be rerun.
#
#   model_check.sh request OUT MODEL SEARCH.yaml TRACE_SUBPATH [RECIPE [ROPE_THETA]]
#       Request from SEARCH (model, trace subPath and Planner from planner.json set here) plus the
#       recipe as baseline when given; waits for the Run; saves run.json, cand-*.json, pick.txt.
#       PLANNER_JSON=path overrides env/aws-dev-02/planner.json.
#   model_check.sh deploy  OUT CANDIDATE|DGD.json DGD   export the Candidate (or take a rendered DGD file)
#       unchanged, create, wait Ready. STATIC=1 removes the Planner component.
#   model_check.sh serve   OUT DGD MODEL LONG_TOKENS TRACE.jsonl
#       smoke (incl. a LONG_TOKENS prompt) and a replay of TRACE from the client Pod; phases.json
#   model_check.sh down    OUT DGD               delete, wait for no Pods, GPU-h from monitor.tsv
#   model_check.sh served  OUT MODEL SEARCH.yaml TRACE_SUBPATH
#       simulate the shape actually served during the replay (dgd-at-replay.json without its
#       Planner) as a Request baseline on the same trace; writes served-sim.json, whose
#       status.metrics pred_vs_measured.py reads like a Candidate's
#
# Needs evalkit/env.sh (kubeconfig, context, namespace) and a client Pod (client.yaml).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); EX=$(dirname "$HERE")
source "$HERE/env.sh"
step=$1; OUT=$2; shift 2; ORIG=$PWD; mkdir -p "$OUT"; cd "$OUT"
abs() { case $1 in /*|"") echo "$1" ;; *) echo "$ORIG/$1" ;; esac; }
ts() { date -u +%FT%TZ; }
log() { echo "$(ts) $*" | tee -a steps.log; }

# The load client must be Running before any GPU is requested: a Succeeded/Failed Pod accepts no exec.
client_ready() {
  local ph; ph=$(k get pod e2e-client -o jsonpath='{.status.phase}' 2>/dev/null || true)
  if [ "$ph" != Running ]; then
    [ -n "$ph" ] && { log "e2e-client phase=$ph: recreating"; k delete pod e2e-client --wait=true; }
    k create -f "$HERE/client.yaml"; k wait pod/e2e-client --for=condition=Ready --timeout=10m
  fi
}

case $step in
request)
  MODEL=$1 SEARCH=$(abs "$2") TRACE=$3 RECIPE=$(abs "${4:-}") THETA=${5:-}
  NAME=$(basename "$OUT" | tr '[:upper:]_.' '[:lower:]--')
  python3 - "$SEARCH" "$MODEL" "$TRACE" "$NAME" "$(abs "${PLANNER_JSON:-$EX/env/aws-dev-02/planner.json}")" > search.yaml <<'PY'
import json, sys, yaml
s = yaml.safe_load(open(sys.argv[1]))
s["metadata"]["name"] = sys.argv[4]
s["spec"]["model"]["name"] = sys.argv[2]
s["spec"]["workload"]["trace"]["source"]["persistentVolumeClaim"]["subPath"] = sys.argv[3]
s["spec"]["aisim"]["inputOverrides"].get("engine", {}).pop("context_length", None)
s["spec"]["planner"] = {"config": json.load(open(sys.argv[5]))}
print(yaml.safe_dump(s))
PY
  if [ -n "$RECIPE" ]; then
    python3 "$EX/baseline_request.py" search.yaml "$RECIPE" --name "$NAME" ${THETA:+--rope-theta "$THETA"} > request.yaml
  else
    cp search.yaml request.yaml
  fi
  k delete dgdr "$NAME" --ignore-not-found --wait=true >/dev/null
  k create -f request.yaml && log "request $NAME created"
  for i in $(seq 120); do
    run=$(kr get dgdrrun -o json | jq -c --arg n "$NAME" '[.items[] | select(any(.metadata.ownerReferences[]?; .name == $n))][0] // empty')
    phase=$(echo "${run:-{\}}" | jq -r '.status.phase // empty')
    [ "$phase" = Succeeded ] || [ "$phase" = Failed ] && break; sleep 15; done
  echo "$run" > run.json; log "run phase=$phase"
  for c in $(jq -r '.status.candidateRefs[]?.name' run.json); do kr get dgdc "$c" -o json > "cand-$c.json"; done
  # The skill's rule: drop Candidates under 99% simulated SLA attainment or not Deployable, rank by
  # goodput/GPU; the recipe baseline for comparison.
  { jq -r '"baseline\t\(.status.baseline.metrics.usedGpus // "-")\t\((.status.baseline.metrics.goodput_completed_requests // 0) / (.status.baseline.metrics.completed_requests // 1) * 100 | floor)\t\((.status.baseline.metrics.goodput_output_throughput_tok_s // 0) / (.status.baseline.metrics.usedGpus // 1) | floor)\t-"' run.json
    for f in cand-*.json; do [ -f "$f" ] || continue; jq -r '"\(.metadata.name)\t\(.status.metrics.usedGpus)\t\(.status.metrics.goodput_completed_requests / .status.metrics.completed_requests * 100 | floor)\t\(.status.metrics.goodput_output_throughput_tok_s / .status.metrics.usedGpus | floor)\t\([.status.conditions[] | select(.type=="Deployable") | .status][0])"' "$f"; done
  } | sort -t$'\t' -k4 -nr > pick.txt
  sed -i '1i name\tgpus\tsla%\tgoodput/GPU\tdeployable' pick.txt; cat pick.txt ;;
deploy)
  CAND=$1 DGD=$2
  client_ready
  if [ -f "$ORIG/$CAND" ] || [ -f "$CAND" ]; then  # a rendered DGD file (recipe_to_dgd.sh)
    F=$(abs "$CAND"); jq --arg n "$DGD" '.metadata.name = $n' "$F" > dgd.json
    jq -S .spec "$F" > cand-spec.json; log "dgd.json from file $F"
  else
    k get dgdc "$CAND" -o json | jq -S .spec > cand-spec.json
    jq --arg n "$DGD" --arg ns "$NS" '{apiVersion: "nvidia.com/v1beta1", kind: "DynamoGraphDeployment",
      metadata: {name: $n, namespace: $ns}, spec: .}' cand-spec.json > dgd.json
  fi
  if [ "${STATIC:-0}" = 1 ]; then  # the same shape without its Planner: static at the Candidate's size
    jq '.spec.components |= map(select(.type != "planner"))' dgd.json > dgd.tmp && mv dgd.tmp dgd.json
    log "STATIC=1: Planner component removed"
  fi
  jq -S .spec dgd.json > dgd-spec.json
  if cmp -s cand-spec.json dgd-spec.json; then log "dgd.json spec identical to source $CAND"
  else diff cand-spec.json dgd-spec.json > dgd-vs-source.diff || true; log "dgd.json differs from source $CAND: dgd-vs-source.diff"; fi
  (setsid nohup "$HERE/monitor.sh" "$DGD" "$OUT/monitor.tsv" > /dev/null 2>&1 < /dev/null & echo $! > monitor.pid)
  k create -f dgd.json && log "dgd $DGD created"
  "$HERE/waitdgd.sh" "$DGD" | tee -a steps.log; log "dgd $DGD ready"
  k get pods -o wide -l "nvidia.com/dynamo-graph-deployment-name=$DGD" > pods.txt ;;
serve)
  DGD=$1 MODEL=$2 LONG=$3 TRACE=$(abs "$4")
  client_ready
  for f in "$HERE/smoke.py" "$HERE/replay.py" "$TRACE"; do "$HERE/put.sh" "$f" "/tmp/$(basename "$f")"; done
  apiwait; SVC=$(kr get svc -l nvidia.com/dynamo-graph-deployment-name=$DGD -o json | jq -r '.items[] | select(.metadata.name|test("frontend")) | .metadata.name' | head -1)
  log "smoke via $SVC"
  kx e2e-client -- python3 /tmp/smoke.py "http://$SVC:8000" "$MODEL" "$LONG" > smoke.jsonl 2> smoke.err || log "smoke exit $?"
  cat smoke.jsonl
  kr get dgd "$DGD" -o json > dgd-at-replay.json
  "$HERE/start-replay.sh" "$DGD" "/tmp/$(basename "$TRACE")" replay --model "$MODEL" --tokenizer "$MODEL" | tee -a steps.log
  log "replay started"; WRC=0; "$HERE/waitreplay.sh" replay > wait.log || WRC=$?; tail -3 wait.log | tee -a steps.log
  for i in 1 2 3; do apiwait; kx e2e-client -- cat /tmp/replay-results.jsonl > results.jsonl && break; done
  kx e2e-client -- tail -5 /tmp/replay-replay.log > replay.log || true
  [ "$WRC" = 0 ] || { log "replay INCOMPLETE (waitreplay exit $WRC); not scored"; exit 1; }
  python3 "$HERE/phases.py" results.jsonl --expect "$(wc -l < "$TRACE")" > phases.json || { log "replay INCOMPLETE: $(python3 "$HERE/phases.py" results.jsonl --expect "$(wc -l < "$TRACE")" 2>&1 | tail -1)"; exit 1; }
  jq -c .all phases.json
  kr get dgd "$DGD" -o json > dgd-after-replay.json
  # Spec and Ready GPU Pods over the replay window, from monitor.tsv (endpoints alone miss changes).
  t0=$(grep "replay started" steps.log | tail -1 | cut -d" " -f1)
  t1=$(ts)
  awk -F'\t' -v a="$t0" -v b="$t1" 'NR>1 && $1>=a && $1<=b {print $2"\t"$4}' "$OUT/monitor.tsv" | sort -u > replay-shapes.tsv
  if [ "$(wc -l < replay-shapes.tsv)" -le 1 ]; then log "shape constant during replay: $(tr '\t\n' '  ' < replay-shapes.tsv)"
  else log "shape CHANGED during replay (spec, ready GPU Pods): $(tr '\t\n' ' ;' < replay-shapes.tsv)"; fi
  kr logs -l "nvidia.com/dynamo-graph-deployment-name=$DGD,nvidia.com/dynamo-component-type=planner" --tail=-1 > planner.log 2>&1 || true
  grep -a "readiness=" planner.log | head -5 | tee planner-seed.txt || true ;;
down)
  DGD=$1
  k delete dgd "$DGD" --wait=true; log "dgd $DGD deleted"
  for i in $(seq 60); do [ -z "$(k get pods -l nvidia.com/dynamo-graph-deployment-name=$DGD -o name)" ] && break; sleep 5; done
  log "no pods for $DGD"; sleep 20; kill "$(cat monitor.pid)" 2>/dev/null || true
  python3 "$HERE/gpuhours.py" monitor.tsv | tee gpuh.txt ;;
served)
  MODEL=$1 SEARCH=$(abs "$2") TRACE=$3
  jq '{apiVersion, kind, metadata: {name: .metadata.name}, spec: (.spec | .components |= map(select(.type != "planner")))}' \
    dgd-at-replay.json > served-recipe.json
  NAME=$(basename "$OUT" | tr '[:upper:]_.' '[:lower:]--')-served
  python3 - "$SEARCH" "$MODEL" "$TRACE" > served-search.yaml <<'PY'
import sys, yaml
s = yaml.safe_load(open(sys.argv[1]))
s["spec"]["model"]["name"] = sys.argv[2]
s["spec"]["workload"]["trace"]["source"]["persistentVolumeClaim"]["subPath"] = sys.argv[3]
s["spec"]["aisim"]["inputOverrides"].get("engine", {}).pop("context_length", None)
print(yaml.safe_dump(s))
PY
  python3 -c 'import json,yaml,sys; yaml.safe_dump(json.load(open("served-recipe.json")), sys.stdout)' > served-recipe.yaml
  python3 "$EX/baseline_request.py" served-search.yaml served-recipe.yaml --name "$NAME" --baseline-name served > served-request.yaml
  k delete dgdr "$NAME" --ignore-not-found --wait=true >/dev/null; k create -f served-request.yaml
  for i in $(seq 120); do
    run=$(kr get dgdrrun -o json | jq -c --arg n "$NAME" '[.items[] | select(any(.metadata.ownerReferences[]?; .name == $n))][0] // empty')
    phase=$(echo "${run:-{\}}" | jq -r '.status.phase // empty')
    [ "$phase" = Succeeded ] || [ "$phase" = Failed ] && break; sleep 15; done
  echo "$run" | jq '{metadata: {name: "served"}, status: {metrics: .status.baseline.metrics}}' > served-sim.json
  log "served simulation phase=$phase"; jq -c '.status.metrics | {usedGpus, completed_requests, goodput_completed_requests, median_ttft_ms, p90_ttft_ms, median_itl_ms, p90_itl_ms}' served-sim.json
  k delete dgdr "$NAME" --wait=false ;;
*) echo "unknown step $step" >&2; exit 2 ;;
esac
