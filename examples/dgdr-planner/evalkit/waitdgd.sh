#!/usr/bin/env bash
# Bounded wait (<= 30 min) for a DGD to reach state successful; prints state transitions and the final state.
set -uo pipefail
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}; CTX=${CTX:-dgdr-aws}; NS=${NS:-dgdr}
prev=""; for i in $(seq 180); do
  s=$(kubectl --context $CTX -n $NS get dgd "$1" -o jsonpath='{.status.state}' 2>/dev/null) || { sleep 5; continue; }
  [ "$s" != "$prev" ] && echo "$(date -u +%T) $1 state=$s"; prev=$s
  [ "$s" = successful ] && exit 0; [ "$s" = failed ] && exit 1; sleep 10; done; echo "timeout state=$s"; exit 2
