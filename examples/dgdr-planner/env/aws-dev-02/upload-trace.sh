#!/usr/bin/env bash
# Put a trace file on PVC my-traces (created if missing) in namespace $NS (default dgdr) of the
# cluster in $VCKUBE (default /tmp/vc-aws.kubeconfig), context $CTX (default: its current one).
# Usage: upload-trace.sh FILE [NAME]
# Streams through the vcluster port-forward break on long uploads, so the file travels as a
# ConfigMap (binaryData, < 1 MiB; `create`, not `apply`) and a one-shot pod copies it into the PVC.
set -euo pipefail
FILE=$1; NAME=${2:-$(basename "$FILE")}
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}
NS=${NS:-dgdr}
K=(kubectl ${CTX:+--context "$CTX"} -n "$NS")
"${K[@]}" get pvc my-traces >/dev/null 2>&1 || "${K[@]}" create -f - <<PVC
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: my-traces, namespace: $NS}
spec: {accessModes: [ReadWriteOnce], resources: {requests: {storage: 1Gi}}}
PVC
"${K[@]}" delete configmap/trace-upload pod/trace-upload --ignore-not-found --wait=true >/dev/null
"${K[@]}" create configmap trace-upload --from-file="$NAME=$FILE"
"${K[@]}" create -f - <<POD
apiVersion: v1
kind: Pod
metadata: {name: trace-upload, namespace: $NS}
spec:
  restartPolicy: Never
  containers:
  - name: c
    image: mirror.gcr.io/library/busybox:1.36
    command: [sh, -c, "cp /in/$NAME /out/$NAME && ls -l /out/$NAME"]
    volumeMounts: [{name: in, mountPath: /in}, {name: out, mountPath: /out}]
  volumes:
  - {name: in, configMap: {name: trace-upload}}
  - {name: out, persistentVolumeClaim: {claimName: my-traces}}
POD
"${K[@]}" wait pod/trace-upload --for=jsonpath='{.status.phase}'=Succeeded --timeout=5m
"${K[@]}" logs trace-upload
"${K[@]}" delete configmap/trace-upload pod/trace-upload --wait=false >/dev/null
