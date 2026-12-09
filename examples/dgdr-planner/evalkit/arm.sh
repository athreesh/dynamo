#!/usr/bin/env bash
# Evaluation only: one head-to-head arm, end to end. deploy (Candidate or rendered DGD file),
# serve (smoke incl. LONG_TOKENS, then a replay of TRACE), down; the DGD is deleted whatever happens,
# and a watchdog deletes it after CAP_MIN minutes even if a step hangs.
#   arm.sh OUT SOURCE DGD MODEL LONG_TOKENS TRACE.jsonl [CAP_MIN]
#   STATIC=1 removes the Planner component (see model_check.sh deploy).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/env.sh"
OUT=$(mkdir -p "$1" && realpath "$1"); SRC=$2 DGD=$3 MODEL=$4 LONG=$5 TRACE=$(realpath "$6") CAP=${7:-60}
[ -f "$SRC" ] && SRC=$(realpath "$SRC")
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/steps.log"; }
down() { k get dgd "$DGD" >/dev/null 2>&1 && "$HERE/model_check.sh" down "$OUT" "$DGD"; }
( sleep $((CAP * 60)); log "WATCHDOG: ${CAP} min cap reached, deleting $DGD"; down ) &
WD=$!
trap 'kill $WD 2>/dev/null; down' EXIT
log "arm start: source=$SRC dgd=$DGD static=${STATIC:-0} trace=$TRACE cap=${CAP}m"
if "$HERE/model_check.sh" deploy "$OUT" "$SRC" "$DGD" && \
   "$HERE/model_check.sh" serve "$OUT" "$DGD" "$MODEL" "$LONG" "$TRACE"; then
  log "ARM OK"
else
  log "ARM FAILED"
fi
