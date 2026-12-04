#!/usr/bin/env bash
# kubectl exec credential plugin for the dgdr-aws vcluster: reads the client certificate and key from the
# vcluster's Secret on the host on each call and prints an ExecCredential. The kubeconfig written by
# install.sh holds only the server, the public CA and this command, so no private key is stored on disk.
# Env: CONTEXT (host kube context), NS (host namespace), VC (vcluster name), HOST_KUBECONFIG (default
# ~/.kube/config; kubectl hands the plugin the vcluster KUBECONFIG, which has no host context).
set -euo pipefail
KUBECONFIG="${HOST_KUBECONFIG:-$HOME/.kube/config}" kubectl --context "${CONTEXT:?}" -n "${NS:?}" get secret "vc-${VC:-dgdr-aws}" -o jsonpath='{.data.config}' \
  | python3 -c 'import base64, json, sys
import yaml
cfg = yaml.safe_load(base64.b64decode(sys.stdin.read()))
user = cfg["users"][0]["user"]
print(json.dumps({
    "apiVersion": "client.authentication.k8s.io/v1",
    "kind": "ExecCredential",
    "status": {
        "clientCertificateData": base64.b64decode(user["client-certificate-data"]).decode(),
        "clientKeyData": base64.b64decode(user["client-key-data"]).decode(),
    },
}))'
