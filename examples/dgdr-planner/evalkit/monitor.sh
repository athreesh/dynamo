#!/usr/bin/env bash
# Every 15 s: UTC time, replicas per GPU component (spec, e.g. "decode=2,prefill=1"), GPU Pods
# total (terminating ones still hold GPUs) / Ready / Pending, and GPUs requested by all of the DGD's Pods.
# Usage: monitor.sh DGD OUT.tsv   (run under setsid nohup; stop with kill)
set -uo pipefail
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}; CTX=${CTX:-dgdr-aws}; NS=${NS:-dgdr}
k() { kubectl --context "$CTX" -n "$NS" "$@"; }
echo -e "utc\tspec_replicas\tpods\tready\tpending\tgpus" >> "$2"
while true; do
  rep=$(k get dgd "$1" -o json 2>/dev/null | jq -r '[.spec.components[] | select(.type=="decode" or .type=="prefill" or .type=="worker") | "\(.type)=\(.replicas)"] | join(",")')
  pj=$(k get pods -l "nvidia.com/dynamo-graph-deployment-name=$1" -o json 2>/dev/null) || { sleep 5; continue; }
  echo "$pj" | jq -r --arg t "$(date -u +%FT%TZ)" --arg r "$rep" '[.items[]
    | select((.spec.containers[0].resources.limits["nvidia.com/gpu"] // "0" | tonumber) > 0)] |
    [$t, $r, length, (map(select(any(.status.conditions[]?; .type=="Ready" and .status=="True"))) | length),
     (map(select(.status.phase=="Pending")) | length),
     (map(.spec.containers[0].resources.limits["nvidia.com/gpu"] // "0" | tonumber) | add // 0)] | @tsv' >> "$2"
  sleep 15
done
