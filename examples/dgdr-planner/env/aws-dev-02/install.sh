#!/usr/bin/env bash
# Install (or upgrade) the DGDR environment on dynamo-aws-dev-02. Idempotent.
#   CONTEXT  host kube context (default nv-prd-dgxc.teleport.sh-dynamo-aws-dev-02)
#   NS       host namespace     (default amaddipoti-dgdr-tryout)
#   TAG      fork image tag from build-images.sh (unset: nightly images)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(git -C "$HERE" rev-parse --show-toplevel)
CONTEXT=${CONTEXT:-nv-prd-dgxc.teleport.sh-dynamo-aws-dev-02}; NS=${NS:-amaddipoti-dgdr-tryout}
# Fork operator only: worker images derive from this published nightly (the nightly operator lacks the flag).
NIGHTLY_PLANNER=${NIGHTLY_PLANNER:-nvcr.io/nvidia/ai-dynamo/dynamo-planner-nightly:20261130-9f1f082}
case ":${KUBECONFIG:-}:" in *":${VCKUBE:-/tmp/vc-aws.kubeconfig}:"*)
  echo "KUBECONFIG points at the vcluster; run with the host kubeconfig (unset KUBECONFIG)" >&2; exit 1;; esac
# Host kubeconfig the credential plugin uses (kubectl hands the plugin the vcluster KUBECONFIG instead).
HOST_KUBECONFIG=$(python3 -c 'import os, sys; print(os.pathsep.join(os.path.abspath(p) for p in sys.argv[1].split(os.pathsep) if p))' "${KUBECONFIG:-$HOME/.kube/config}")
VCKUBE=${VCKUBE:-/tmp/vc-aws.kubeconfig}; PORT=${PORT:-8444}; REG=${REG:-ghcr.io/athreesh}

helm repo add loft https://charts.loft.sh >/dev/null 2>&1 || true
VCLUSTER_CHART=vcluster-0.31.3
# vCluster does not support downgrades; a release on another chart version needs teardown.sh first.
installed=$(helm list -n "$NS" --kube-context "$CONTEXT" -f '^dgdr-aws$' -o json | python3 -c 'import json, sys; print(" ".join(r["chart"] for r in json.load(sys.stdin)))')
if [ -n "$installed" ] && [ "$installed" != "$VCLUSTER_CHART" ]; then
  echo "dgdr-aws is installed as $installed, not $VCLUSTER_CHART: run ./teardown.sh, then install again" >&2; exit 1
fi
helm upgrade --install dgdr-aws loft/vcluster --version "${VCLUSTER_CHART#vcluster-}" -n "$NS" --kube-context "$CONTEXT" \
  -f "$HERE/vcluster-values.yaml" --wait --timeout 10m
# Host-side free-GPU reporter (gpu-availability.yaml), synced into the vcluster for preflight.
REPORTER_IMAGE=${TAG:+$REG/dynamo-planner:$TAG}; REPORTER_IMAGE=${REPORTER_IMAGE:-$NIGHTLY_PLANNER}
kubectl --context "$CONTEXT" -n "$NS" get configmap dgdr-gpu-availability >/dev/null 2>&1 \
  || kubectl --context "$CONTEXT" -n "$NS" create configmap dgdr-gpu-availability
kubectl --context "$CONTEXT" -n "$NS" create configmap dgdr-gpu-availability-script \
  --from-file="$HERE/gpu-availability.py" --dry-run=client -o yaml | kubectl --context "$CONTEXT" -n "$NS" apply -f -
sed -e "s|__NS__|$NS|g" -e "s|__IMAGE__|$REPORTER_IMAGE|" "$HERE/gpu-availability.yaml" | kubectl --context "$CONTEXT" -n "$NS" apply -f -
kubectl --context "$CONTEXT" -n "$NS" rollout restart deploy/dgdr-gpu-availability >/dev/null

# Reach the vcluster API through a restarting port-forward (tmux session vcaws).
tmux has-session -t vcaws 2>/dev/null || tmux new-session -d -s vcaws -e "KUBECONFIG=$HOST_KUBECONFIG" \
  "while true; do kubectl --context $CONTEXT -n $NS port-forward svc/dgdr-aws $PORT:443; sleep 2; done"
# Kubeconfig without the client key: server, public CA, and vc-credential.sh as an exec plugin that reads
# the cert/key from the host Secret per call. Created 0600 from the start.
CA=$(kubectl --context "$CONTEXT" -n "$NS" get secret vc-dgdr-aws -o jsonpath='{.data.config}' | base64 -d \
  | python3 -c 'import sys, yaml; print(yaml.safe_load(sys.stdin)["clusters"][0]["cluster"]["certificate-authority-data"])')
(umask 077; cat > "$VCKUBE" <<KUBECONFIG
apiVersion: v1
kind: Config
clusters:
- name: dgdr-aws
  cluster: {server: "https://127.0.0.1:$PORT", certificate-authority-data: "$CA"}
users:
- name: dgdr-aws
  user:
    exec:
      apiVersion: client.authentication.k8s.io/v1
      command: "$HERE/vc-credential.sh"
      env: [{name: CONTEXT, value: "$CONTEXT"}, {name: NS, value: "$NS"}, {name: VC, value: dgdr-aws}, {name: HOST_KUBECONFIG, value: "$HOST_KUBECONFIG"}]
      interactiveMode: Never
contexts:
- name: dgdr-aws
  context: {cluster: dgdr-aws, user: dgdr-aws}
current-context: dgdr-aws
KUBECONFIG
)
export KUBECONFIG=$VCKUBE
for i in $(seq 90); do kubectl get ns >/dev/null 2>&1 && break; sleep 2; done
kubectl get ns >/dev/null || { echo "vcluster API not reachable through $VCKUBE after 3 min" >&2; exit 1; }

kubectl apply -f "$HERE/model-cache.yaml"
kubectl apply -f "$HERE/request-traces.yaml"
# update (not build): rebuilds the local operator subchart so fork chart changes are installed.
helm dependency update --skip-refresh "$REPO/deploy/helm/charts/platform" >/dev/null
"$HERE/check-images.sh"
# Cluster profile (fork operator only): merged into every Candidate the Runs emit.
profile_json() { python3 -c 'import json, sys, yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1]))))' "$HERE/cluster-profile.yaml"; }
set_images=()
if [ -n "${TAG:-}" ]; then
  set_images=(--set "dynamo-operator.controllerManager.manager.image.repository=$REG/dynamo-operator"
              --set "dynamo-operator.controllerManager.manager.image.tag=$TAG"
              --set "dynamo-operator.controllerManager.manager.dgdrDefaultImage=$REG/dynamo-planner:$TAG"
              --set "dynamo-operator.controllerManager.manager.dgdrRuntimeImageSource=$NIGHTLY_PLANNER"
              --set-json "dynamo-operator.controllerManager.manager.dgdrClusterProfile=$(profile_json)")
fi
helm upgrade --install dgdr-platform "$REPO/deploy/helm/charts/platform" -n dynamo-system --create-namespace \
  -f "$HERE/platform-values.yaml" "${set_images[@]}" --wait --timeout 10m
kubectl -n dynamo-system get deploy -o jsonpath='{range .items[*]}{.metadata.name} {.spec.template.spec.containers[0].image}{"\n"}{end}'
