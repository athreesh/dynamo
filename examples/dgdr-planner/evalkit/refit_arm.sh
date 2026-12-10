#!/usr/bin/env bash
# Evaluation only: the "Candidate + Planner" and "re-fit + Planner" arms of a head-to-head, on one
# live deployment. Deletes the DGD whatever happens; a watchdog deletes it after CAP_MIN minutes.
#   refit_arm.sh OUT CANDIDATE DGD MODEL TRACE.jsonl SEARCH.yaml PLANNER.json CAP_MIN [ROPE_THETA]
#   1. deploy CANDIDATE with its Planner; replay TRACE              -> OUT/before (Candidate + Planner)
#   2. cut the replay's window of recorded traffic (refit.py cut)
#   3. re-fit Request with the live DGD as baseline (refit.py request); wait; choose by the skill's
#      rule (pick.sh --choose); refit.py diff -> approval record
#   4. apply it (refit.py apply --recreate). The approval is the run's delegation (GOAL Constraints,
#      2026-12-09); the record and diff are kept for the decision log
#   5. replay TRACE again                                            -> OUT/after (re-fit + Planner)
# With no Candidate meeting the rule, step 4 and 5 are skipped and the arm says so.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); EX=$(dirname "$HERE"); source "$HERE/env.sh"
OUT=$(mkdir -p "$1" && realpath "$1"); CAND=$2 DGD=$3 MODEL=$4
TRACE=$(realpath "$5") SEARCH=$(realpath "$6") PLANNER=$(realpath "$7") CAP=$8 THETA=${9:-}
mkdir -p "$OUT/before" "$OUT/after" "$OUT/refit"
ln -sfn ../before/monitor.tsv "$OUT/after/monitor.tsv"  # one monitor (started by deploy in before/) covers both replays
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/steps.log"; }
down() { k get dgd "$DGD" >/dev/null 2>&1 && "$HERE/model_check.sh" down "$OUT/before" "$DGD"; }  # the monitor (whole arm) runs from before/
( sleep $((CAP * 60)); log "WATCHDOG: ${CAP} min cap reached, deleting $DGD"; down ) &
WD=$!
trap 'kill $WD 2>/dev/null; down' EXIT
R=(python3 "$EX/refit.py" --context "$CTX" -n "$NS")
log "refit arm start: candidate=$CAND dgd=$DGD trace=$TRACE cap=${CAP}m"

"$HERE/model_check.sh" deploy "$OUT/before" "$CAND" "$DGD" || { log "ARM FAILED: deploy"; exit 1; }
"$HERE/model_check.sh" serve "$OUT/before" "$DGD" "$MODEL" 1000 "$TRACE" || { log "ARM FAILED: before replay"; exit 1; }
log "BEFORE OK"
# The replay's own window: from its start to now, plus a minute of margin.
start=$(grep "replay started" "$OUT/before/steps.log" | tail -1 | cut -d' ' -f1)
mins=$(( ( $(date -u +%s) - $(date -u -d "$start" +%s) ) / 60 + 1 ))
cd "$OUT/refit"
W=$("${R[@]}" cut "$DGD" --minutes "$mins" 2> cut.err | tail -1) || { log "ARM FAILED: cut ($(tail -1 cut.err))"; exit 1; }
log "window $W ($mins min)"
NAME="$DGD-refit"
# The search file may be another model's (a shared example): score the arm's MODEL, and only then drop
# the example's engine context_length (it belongs to the other model); a matching file keeps its cap.
python3 -c 'import sys, yaml
s = yaml.safe_load(open(sys.argv[1]))
if s["spec"]["model"]["name"] != sys.argv[2]:
    s["spec"]["model"]["name"] = sys.argv[2]
    s["spec"].get("aisim", {}).get("inputOverrides", {}).get("engine", {}).pop("context_length", None)
print(yaml.safe_dump(s))' \
  "$SEARCH" "$MODEL" > search.yaml
"${R[@]}" request "$DGD" search.yaml --window "$W" --name "$NAME" --planner "$PLANNER" \
  ${THETA:+--rope-theta "$THETA"} > refit.yaml || { log "ARM FAILED: request"; exit 1; }
k delete dgdr "$NAME" --ignore-not-found --wait=true >/dev/null
k create -f refit.yaml >/dev/null || { log "ARM FAILED: re-fit request rejected at create"; exit 1; }
log "re-fit request $NAME created"
if ! PICK=$("$HERE/pick.sh" "$NAME" --choose 2>> steps.log); then
  log "NO RE-FIT: no Candidate meets the rule (refit/pick.txt); the live shape stays"; exit 0
fi
log "re-fit pick $PICK"
"${R[@]}" diff "$DGD" "$PICK" --record approval.json > refit.diff 2> diff.err || { log "ARM FAILED: diff"; exit 1; }
log "APPLY under the delegation: $PICK (refit/refit.diff, refit/approval.json)"
"${R[@]}" apply "$DGD" "$PICK" --approved approval.json --recreate > apply.out 2>&1 || { log "ARM FAILED: apply ($(tail -1 apply.out))"; exit 1; }
"$HERE/waitdgd.sh" "$DGD" | tee -a steps.log; log "re-fit shape ready"
k get dgd "$DGD" -o json > "$OUT/after/dgd-applied.json"
"$HERE/model_check.sh" serve "$OUT/after" "$DGD" "$MODEL" 1000 "$TRACE" || { log "ARM FAILED: after replay"; exit 1; }
log "ARM OK"
