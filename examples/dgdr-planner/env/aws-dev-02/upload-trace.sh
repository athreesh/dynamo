#!/usr/bin/env bash
# Put a trace file on PVC my-traces (created if missing) in namespace $NS (default dgdr) of the
# cluster in $VCKUBE (default /tmp/vc-aws.kubeconfig), context $CTX (default: its current one).
# Usage: upload-trace.sh FILE [NAME]
# Streams through the vcluster port-forward break on long uploads, so the file travels as a
# ConfigMap per 900 KiB part (binaryData; `create`, not `apply`) and a one-shot pod joins the parts
# into the PVC, checking the md5.
set -euo pipefail
FILE=$1; NAME=${2:-$(basename "$FILE")}
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}
NS=${NS:-dgdr}
K=(kubectl ${CTX:+--context "$CTX"} -n "$NS")
U=trace-upload-$$-$RANDOM  # objects this run owns; never touches another run's
"${K[@]}" get pvc my-traces >/dev/null 2>&1 || "${K[@]}" create -f - <<PVC
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: my-traces, namespace: $NS}
spec: {accessModes: [ReadWriteOnce], resources: {requests: {storage: 1Gi}}}
PVC
# Files over ~1 MiB go as 900 KiB parts, one ConfigMap each, joined in the Pod and checked by md5.
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
split -b 900k -d -a 3 "$FILE" "$TMP/p"
PARTS=$(cd "$TMP" && ls); VOLS=""; MNTS=""; CAT=""
for p in $PARTS; do
  "${K[@]}" create configmap "$U-$p" --from-file="part=$TMP/$p" >/dev/null
  VOLS="$VOLS
  - {name: $p, configMap: {name: $U-$p}}"
  MNTS="$MNTS, {name: $p, mountPath: /in/$p}"
  CAT="$CAT /in/$p/part"
done
SUM=$(md5sum < "$FILE" | cut -d' ' -f1)
"${K[@]}" create -f - <<POD
apiVersion: v1
kind: Pod
metadata: {name: $U, namespace: $NS}
spec:
  restartPolicy: Never
  containers:
  - name: c
    image: mirror.gcr.io/library/busybox:1.36
    command: [sh, -c, "cat$CAT > /out/$NAME.tmp && [ \\"\$\$(md5sum < /out/$NAME.tmp | cut -d' ' -f1)\\" = $SUM ] && mv /out/$NAME.tmp /out/$NAME && ls -l /out/$NAME"]
    volumeMounts: [{name: out, mountPath: /out}$MNTS]
  volumes:
  - {name: out, persistentVolumeClaim: {claimName: my-traces}}$VOLS
POD
"${K[@]}" wait pod/$U --for=jsonpath='{.status.phase}'=Succeeded --timeout=5m
"${K[@]}" logs "$U"
"${K[@]}" delete pod/$U --wait=false >/dev/null
for p in $PARTS; do "${K[@]}" delete configmap/"$U-$p" --wait=false >/dev/null; done
