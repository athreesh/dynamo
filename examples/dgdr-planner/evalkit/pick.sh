#!/usr/bin/env bash
# Evaluation only. In the current directory: wait (<= 30 min) for the Run of Request NAME, save
# run.json and cand-*.json, and write pick.txt ranked by simulated goodput/GPU with the recipe or
# live baseline. With --choose, wait for Deployable to settle and print the first Candidate that
# meets the skill's rule (simulated SLA >= 99%, Deployable=True), or exit 1.
set -euo pipefail; source "$(dirname "$0")/env.sh"
NAME=$1; CHOOSE=${2:-}
log() { echo "$(date -u +%FT%TZ) $*" | tee -a steps.log >&2; }
for i in $(seq 120); do
  run=$(kr get dgdrrun -o json | jq -c --arg n "$NAME" '[.items[] | select(any(.metadata.ownerReferences[]?; .name == $n))][0] // empty')
  phase=$(echo "${run:-{\}}" | jq -r '.status.phase // empty')
  [ "$phase" = Succeeded ] || [ "$phase" = Failed ] && break; sleep 15; done
echo "$run" > run.json; log "run phase=$phase"
rank() {
  for c in $(jq -r '.status.candidateRefs[]?.name' run.json); do kr get dgdc "$c" -o json > "cand-$c.json"; done
  # The skill's rule: drop Candidates under 99% simulated SLA attainment or not Deployable, rank by
  # goodput/GPU; the baseline for comparison.
  { jq -r '"baseline\t\(.status.baseline.metrics.usedGpus // "-")\t\((.status.baseline.metrics.goodput_completed_requests // 0) / (.status.baseline.metrics.completed_requests // 1) * 100 | floor)\t\((.status.baseline.metrics.goodput_output_throughput_tok_s // 0) / (.status.baseline.metrics.usedGpus // 1) | floor)\t-"' run.json
    for f in cand-*.json; do [ -f "$f" ] || continue; jq -r '"\(.metadata.name)\t\(.status.metrics.usedGpus)\t\(.status.metrics.goodput_completed_requests / .status.metrics.completed_requests * 100 | floor)\t\(.status.metrics.goodput_output_throughput_tok_s / .status.metrics.usedGpus | floor)\t\([.status.conditions[] | select(.type=="Deployable") | .status][0])"' "$f"; done
  } | sort -t$'\t' -k4 -nr > pick.txt
  sed -i '1i name\tgpus\tsla%\tgoodput/GPU\tdeployable' pick.txt
}
rank
if [ "$CHOOSE" = --choose ]; then
  for i in $(seq 12); do grep -q $'\tUnknown$' pick.txt || break; sleep 10; rank; done
  cat pick.txt >&2
  awk -F'\t' 'NR > 1 && $1 != "baseline" && $3 >= 99 && $5 == "True" {print $1; found=1; exit} END {exit !found}' pick.txt
else
  cat pick.txt
fi
