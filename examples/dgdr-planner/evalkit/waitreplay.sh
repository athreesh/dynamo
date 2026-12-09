#!/usr/bin/env bash
# Bounded poll (<= 40 min) until replay TAG in e2e-client prints its summary (wall_s): exit 0.
# Liveness: /proc state of the PID in /tmp/TAG.pid; a zombie (Z, unreaped under the Pod's init) counts as gone.
# Exit 3 if the process is gone without a summary (incomplete), 2 on timeout.
set -uo pipefail
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}; CTX=${CTX:-dgdr-aws}; NS=${NS:-dgdr}
for i in $(seq 80); do
  out=$(kubectl --context $CTX -n $NS exec e2e-client -- sh -c "wc -l < /tmp/$1-results.jsonl; tail -2 /tmp/$1-replay.log; st=\$(sed 's/.*) //' /proc/\$(cat /tmp/$1.pid)/stat 2>/dev/null | cut -c1); [ -n \"\$st\" ] && [ \"\$st\" != Z ] && echo RUNNING || echo STOPPED" 2>/dev/null) || { sleep 10; continue; }
  echo "$(date -u +%T) $(echo $out | tr '\n' ' ' | cut -c1-200)"
  echo "$out" | grep -q 'wall_s' && exit 0
  echo "$out" | grep -q STOPPED && { echo "replay $1 stopped without its summary: incomplete"; exit 3; }
  sleep 30; done; exit 2
