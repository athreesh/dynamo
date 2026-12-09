# Source it: binds kubeconfig, context and namespace (override with VCKUBE, CTX, NS) and defines
# k (kubectl in the namespace), apiwait and kx (exec, then wait for the vcluster API: exec streams
# can drop the port-forward).
set -euo pipefail
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}; CTX=${CTX:-dgdr-aws}; NS=${NS:-dgdr}
k() { kubectl --context "$CTX" -n "$NS" "$@"; }
apiwait() { for _i in $(seq 30); do kubectl --context "$CTX" -n "$NS" get --raw /readyz >/dev/null 2>&1 && return 0; sleep 2; done; return 1; }
kx() { local rc=0; k exec "$@" || rc=$?; sleep 2; apiwait; return $rc; }
# Retry a read-only kubectl call across port-forward restarts.
kr() { local i; for i in 1 2 3 4 5; do k "$@" && return 0; sleep 3; apiwait || true; done; return 1; }
apiwait
