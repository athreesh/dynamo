#!/usr/bin/env bash
# Remove everything install.sh created. The shared FSx data is never touched (PV reclaim Retain).
set -uo pipefail
CONTEXT=${CONTEXT:-nv-prd-dgxc.teleport.sh-dynamo-aws-dev-02}; NS=${NS:-amaddipoti-dgdr-tryout}
VCKUBE=${VCKUBE:-/tmp/vc-aws.kubeconfig}
case ":${KUBECONFIG:-}:" in *":${VCKUBE:-/tmp/vc-aws.kubeconfig}:"*)
  echo "KUBECONFIG points at the vcluster; run with the host kubeconfig (unset KUBECONFIG)" >&2; exit 1;; esac
KUBECONFIG=$VCKUBE kubectl delete dgdr,dgd --all -A --wait=true --timeout=5m || {
  echo "deleting DGDRs/DGDs failed; vcluster kept" >&2; exit 1; }
# No deployment pod may still be writing to the node cache when it is cleaned.
for i in $(seq 60); do
  left=$(KUBECONFIG=$VCKUBE kubectl get pods -A -l nvidia.com/dynamo-graph-deployment-name -o name) || left=error
  [ -z "$left" ] && break; sleep 5; done
[ -z "$left" ] || { echo "deployment pods still present ($left); vcluster kept" >&2; exit 1; }
# Stop before removing the vcluster (and the kubeconfig a retry needs) if any node keeps the cache.
VCKUBE=$VCKUBE "$(dirname "$0")/clean-compile-cache.sh" || {
  echo "compile cache cleanup failed; vcluster kept. Fix, rerun clean-compile-cache.sh, then teardown.sh" >&2; exit 1; }
KUBECONFIG=$VCKUBE kubectl -n dgdr delete pvc model-cache --wait=true --timeout=2m 2>/dev/null
KUBECONFIG=$VCKUBE kubectl delete pv dgdr-aws-model-cache --wait=true --timeout=2m 2>/dev/null
helm uninstall dgdr-aws -n "$NS" --kube-context "$CONTEXT" --wait
sed -e "s|__NS__|$NS|g" "$(dirname "$0")/gpu-availability.yaml" | kubectl --context "$CONTEXT" -n "$NS" delete --ignore-not-found -f -
kubectl --context "$CONTEXT" -n "$NS" delete --ignore-not-found configmap dgdr-gpu-availability dgdr-gpu-availability-script
tmux kill-session -t vcaws 2>/dev/null
# Synced static PVs on the host are Retain: remove the host PV object (FSx data untouched).
kubectl --context "$CONTEXT" get pv -o name | grep 'vcluster-dgdr-aws-model-cache' | xargs -r kubectl --context "$CONTEXT" delete
kubectl --context "$CONTEXT" get clusterrole,clusterrolebinding -o name | grep -e 'vc-dgdr-aws-v-' -e "dgdr-gpu-availability-$NS" || echo "vcluster cluster RBAC removed"
rm -f "$VCKUBE"   # no key inside, but nothing to keep after the vcluster is gone
