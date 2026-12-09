#!/usr/bin/env bash
# Bounded poll (<= 40 min) until replay TAG in e2e-client prints its summary (wall_s) or its process is gone.
set -uo pipefail
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}; CTX=${CTX:-dgdr-aws}; NS=${NS:-dgdr}
for i in $(seq 80); do
  out=$(kubectl --context $CTX -n $NS exec e2e-client -- sh -c "wc -l < /tmp/$1-results.jsonl; tail -2 /tmp/$1-replay.log; pgrep -f 'replay.py' >/dev/null && echo RUNNING || echo STOPPED" 2>/dev/null) || { sleep 10; continue; }
  echo "$(date -u +%T) $(echo $out | tr '\n' ' ' | cut -c1-200)"
  echo "$out" | grep -q -E 'wall_s|STOPPED' && exit 0
  sleep 30; done; exit 2
