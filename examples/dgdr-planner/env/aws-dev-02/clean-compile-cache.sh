#!/usr/bin/env bash
# Remove this tenant's node-local compile cache (cluster-profile workers.initContainers
# compile-cache-dir) from every GPU node: one short pod per node deletes
# /var/cache/dgdr-compile/amaddipoti-dgdr and the parent only if it is then empty.
# Exits non-zero unless every GPU node reports CLEAN.
# Usage: clean-compile-cache.sh   (VCKUBE, CTX, NS as in upload-trace.sh)
set -euo pipefail
# CLEAN only when rm succeeded and the path is then absent; the optional parent rmdir
# runs after the verdict and cannot change it.
POD_CMD='if rm -rf /c/amaddipoti-dgdr && [ ! -e /c/amaddipoti-dgdr ]; then v=CLEAN; else v=LEFT; fi; rmdir /c 2>/dev/null; echo $v'
[ "${1:-}" = --print-pod-command ] && { printf '%s\n' "$POD_CMD"; exit 0; }
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}
NS=${NS:-dgdr}
K=(kubectl ${CTX:+--context "$CTX"} -n "$NS")
nodes=$("${K[@]}" get nodes -o json | python3 -c 'import json,sys
for n in json.load(sys.stdin)["items"]:
    if int(n["status"].get("allocatable", {}).get("nvidia.com/gpu", "0")) > 0:
        print(n["metadata"]["name"])')
[ -n "$nodes" ] || { echo "no GPU nodes found" >&2; exit 1; }
fail=0
for node in $nodes; do
  pod=clean-compile-cache-$RANDOM
  "${K[@]}" create -f - >/dev/null <<POD
apiVersion: v1
kind: Pod
metadata: {name: $pod, namespace: $NS}
spec:
  restartPolicy: Never
  nodeName: $node
  tolerations: [{operator: Exists}]
  containers:
  - name: c
    image: mirror.gcr.io/library/busybox:1.36
    command: [sh, -c, "$POD_CMD"]
    securityContext: {runAsUser: 0, allowPrivilegeEscalation: false}
    resources: {requests: {cpu: 50m, memory: 32Mi}, limits: {cpu: 200m, memory: 64Mi}}
    volumeMounts: [{name: c, mountPath: /c}]
  volumes: [{name: c, hostPath: {path: /var/cache/dgdr-compile, type: DirectoryOrCreate}}]
POD
  out=TIMEOUT
  if "${K[@]}" wait pod/$pod --for=jsonpath='{.status.phase}'=Succeeded --timeout=3m >/dev/null; then
    out=$("${K[@]}" logs $pod)
  fi
  echo "$node $out"
  [ "$out" = CLEAN ] || fail=1
  "${K[@]}" delete pod $pod --wait=false >/dev/null || echo "could not delete pod $pod" >&2
done
[ $fail = 0 ] || echo "compile cache cleanup incomplete on at least one node" >&2
exit $fail
