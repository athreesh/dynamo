#!/usr/bin/env bash
# Remove this tenant's node-local compile cache (cluster-profile workers.initContainers
# compile-cache-dir) from every GPU node: one short pod per node deletes
# /var/cache/dgdr-compile/amaddipoti-dgdr and the parent only if it is then empty.
# Usage: clean-compile-cache.sh   (VCKUBE, CTX, NS as in upload-trace.sh)
set -euo pipefail
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}
NS=${NS:-dgdr}
K=(kubectl ${CTX:+--context "$CTX"} -n "$NS")
nodes=$("${K[@]}" get nodes -o json | python3 -c 'import json,sys
for n in json.load(sys.stdin)["items"]:
    if int(n["status"].get("allocatable", {}).get("nvidia.com/gpu", "0")) > 0:
        print(n["metadata"]["name"])')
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
    command: [sh, -c, "rm -rf /c/amaddipoti-dgdr; rmdir /c 2>/dev/null; ls -d /c/amaddipoti-dgdr 2>/dev/null && echo LEFT || echo CLEAN"]
    securityContext: {runAsUser: 0, allowPrivilegeEscalation: false}
    resources: {requests: {cpu: 50m, memory: 32Mi}, limits: {cpu: 200m, memory: 64Mi}}
    volumeMounts: [{name: c, mountPath: /c}]
  volumes: [{name: c, hostPath: {path: /var/cache/dgdr-compile, type: DirectoryOrCreate}}]
POD
  "${K[@]}" wait pod/$pod --for=jsonpath='{.status.phase}'=Succeeded --timeout=3m >/dev/null
  echo "$node $("${K[@]}" logs $pod)"
  "${K[@]}" delete pod $pod --wait=false >/dev/null
done
