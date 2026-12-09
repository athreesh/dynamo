#!/usr/bin/env bash
# Every 15 s: UTC time, DGD worker replicas (spec), worker Pods total / Ready / Pending, GPUs requested by its Pods.
# Usage: monitor.sh DGD OUT.tsv   (run under setsid nohup; stop with kill)
set -uo pipefail
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}; CTX=${CTX:-dgdr-aws}; NS=${NS:-dgdr}
k() { kubectl --context "$CTX" -n "$NS" "$@"; }
echo -e "utc\tspec_replicas\tpods\tready\tpending\tgpus" >> "$2"
while true; do
  rep=$(k get dgd "$1" -o jsonpath='{.spec.components[?(@.type=="decode")].replicas}' 2>/dev/null)
  pj=$(k get pods -l "nvidia.com/dynamo-graph-deployment-name=$1,nvidia.com/dynamo-component=worker" -o json 2>/dev/null) || { sleep 5; continue; }
  echo "$pj" | jq -r --arg t "$(date -u +%FT%TZ)" --arg r "$rep" '[.items[] | select(.metadata.deletionTimestamp == null)] |
    [$t, $r, length, (map(select(any(.status.conditions[]?; .type=="Ready" and .status=="True"))) | length),
     (map(select(.status.phase=="Pending")) | length),
     (map(.spec.containers[0].resources.limits["nvidia.com/gpu"] // "0" | tonumber) | add // 0)] | @tsv' >> "$2"
  sleep 15
done
