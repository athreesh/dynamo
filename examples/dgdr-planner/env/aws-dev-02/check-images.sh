#!/usr/bin/env bash
# GPU-free check: render the platform chart with the install values (fork images when TAG is set) and
# assert that v1beta2 Runs use the expected Planner image and derive worker images from the published nightly.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(git -C "$HERE" rev-parse --show-toplevel); REG=${REG:-ghcr.io/athreesh}
EXPECTED_RUNTIME=${EXPECTED_RUNTIME:-nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly:20261130-9f1f082}
set_images=()
if [ -n "${TAG:-}" ]; then
  set_images=(--set "dynamo-operator.controllerManager.manager.dgdrDefaultImage=$REG/dynamo-planner:$TAG")
fi
args=$(helm template dgdr-platform "$REPO/deploy/helm/charts/platform" -n dynamo-system \
  -f "$HERE/platform-values.yaml" "${set_images[@]}" | grep -o -- '--dgdr-[a-z-]*=[^"]*')
planner=$(sed -n 's/^--dgdr-default-image=//p' <<<"$args")
source=$(sed -n 's/^--dgdr-runtime-image-source=//p' <<<"$args")
[ -n "$source" ] || { echo "FAIL: operator has no --dgdr-runtime-image-source (stale subchart? run helm dependency update)"; exit 1; }
runtime=$(cd "$REPO/components/src" && python3 -I -c 'import sys
sys.path.insert(0, ".")
from dynamo.common.container_images import derive_backend_image
print(derive_backend_image(sys.argv[1], "vllm"))' "$source")
echo "planner=$planner runtime-source=$source vllm-runtime=$runtime"
[ "$runtime" = "$EXPECTED_RUNTIME" ] || { echo "FAIL: vllm runtime $runtime != $EXPECTED_RUNTIME"; exit 1; }
if [ -n "${TAG:-}" ] && [ "$planner" != "$REG/dynamo-planner:$TAG" ]; then echo "FAIL: planner $planner"; exit 1; fi
echo "PASS images"
