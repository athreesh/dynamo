#!/usr/bin/env bash
# Build and push the thin fork images. Usage: build-images.sh [TAG]   (default: fork-<short sha>)
# Needs: sudo docker; `gh auth token` with write:packages. Prints the image references it pushed.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel); HERE=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-fork-$(git -C "$REPO" rev-parse --short=10 HEAD)}
REG=${REG:-ghcr.io/athreesh}
[ -z "$(git -C "$REPO" status --porcelain -- deploy/operator components/src)" ] || { echo "uncommitted changes under deploy/operator or components/src; commit first" >&2; exit 1; }
trap 'sudo docker logout ghcr.io >/dev/null 2>&1' EXIT   # do not leave the token in /root/.docker/config.json
gh auth token | sudo docker login ghcr.io -u "$(gh api user -q .login)" --password-stdin >/dev/null
sudo docker build -q -f "$HERE/Dockerfile.operator" -t "$REG/dynamo-operator:$TAG" "$REPO/deploy/operator"
sudo docker build -q -f "$HERE/Dockerfile.planner" -t "$REG/dynamo-planner:$TAG" "$REPO/components/src/dynamo"
for i in dynamo-operator dynamo-planner; do sudo docker push -q "$REG/$i:$TAG"; done
for i in dynamo-operator dynamo-planner; do sudo docker inspect --format '{{index .RepoDigests 0}}' "$REG/$i:$TAG"; done
