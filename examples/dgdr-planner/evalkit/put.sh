#!/usr/bin/env bash
# Copy a local file into the e2e-client Pod. kubectl cp / exec stdin streams drop the vcluster
# port-forward (127.0.0.1:8444, auto-restarted by a tmux loop), so copy through exec -i and wait
# for the API to answer again before and after.
# Usage: put.sh LOCAL REMOTE
set -uo pipefail
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}; CTX=${CTX:-dgdr-aws}; NS=${NS:-dgdr}
k() { kubectl --context "$CTX" -n "$NS" "$@"; }
up() { for i in $(seq 30); do k get pod e2e-client -o name >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
[ -f "$1" ] || { echo "no $1"; exit 1; }
up; k exec -i e2e-client -- sh -c "cat > '$2'" < "$1"; sleep 3; up
[ "$(k exec e2e-client -- md5sum "$2" | cut -d' ' -f1)" = "$(md5sum "$1" | cut -d' ' -f1)" ] && echo "put $2 ok" || { echo "put $2 FAILED"; exit 1; }
