#!/usr/bin/env bash
# GPU-free check: render the platform chart exactly as install.sh does and assert the operator flags
# and the vLLM worker image v1beta2 Runs will derive. TAG set: fork operator + Planner, runtime source pinned
# to the nightly. TAG unset: nightly operator, which must not get flags it does not register.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); REPO=$(git -C "$HERE" rev-parse --show-toplevel); REG=${REG:-ghcr.io/athreesh}
NIGHTLY_PLANNER=${NIGHTLY_PLANNER:-nvcr.io/nvidia/ai-dynamo/dynamo-planner-nightly:20261130-9f1f082}
EXPECTED_RUNTIME=${EXPECTED_RUNTIME:-nvcr.io/nvidia/ai-dynamo/vllm-runtime-nightly:20261130-9f1f082}
set_images=()
if [ -n "${TAG:-}" ]; then
  set_images=(--set "dynamo-operator.controllerManager.manager.image.repository=$REG/dynamo-operator"
              --set "dynamo-operator.controllerManager.manager.image.tag=$TAG"
              --set "dynamo-operator.controllerManager.manager.dgdrDefaultImage=$REG/dynamo-planner:$TAG"
              --set "dynamo-operator.controllerManager.manager.dgdrRuntimeImageSource=$NIGHTLY_PLANNER")
fi
args=$(helm template dgdr-platform "$REPO/deploy/helm/charts/platform" -n dynamo-system \
  -f "$HERE/platform-values.yaml" "${set_images[@]}" | grep -o -- '--\(dgdr-[a-z-]*\|operator-image\)=[^"]*')
operator=$(sed -n 's/^--operator-image=//p' <<<"$args")
planner=$(sed -n 's/^--dgdr-default-image=//p' <<<"$args")
source=$(sed -n 's/^--dgdr-runtime-image-source=//p' <<<"$args")
echo "operator=$operator planner=$planner runtime-source=${source:-<none>}"
if [ -z "${TAG:-}" ]; then
  [ -z "$source" ] || { echo "FAIL: nightly operator would get --dgdr-runtime-image-source, which it does not register"; exit 1; }
  source=$planner
else
  [ "$operator" = "$REG/dynamo-operator:$TAG" ] || { echo "FAIL: operator $operator"; exit 1; }
  [ "$planner" = "$REG/dynamo-planner:$TAG" ] || { echo "FAIL: planner $planner"; exit 1; }
  [ -n "$source" ] || { echo "FAIL: fork operator has no --dgdr-runtime-image-source (stale subchart? helm dependency update)"; exit 1; }
fi
runtime=$(cd "$REPO/components/src" && python3 -I -c 'import sys
sys.path.insert(0, ".")
from dynamo.common.container_images import derive_backend_image
print(derive_backend_image(sys.argv[1], "vllm"))' "$source")
echo "vllm-runtime=$runtime"
[ "$runtime" = "$EXPECTED_RUNTIME" ] || { echo "FAIL: vllm runtime $runtime != $EXPECTED_RUNTIME"; exit 1; }
echo "PASS images"
