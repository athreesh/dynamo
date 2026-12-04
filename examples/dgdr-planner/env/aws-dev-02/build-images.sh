#!/usr/bin/env bash
# Build and push the thin fork images. Usage: build-images.sh [TAG]   (default: fork-<short sha>)
# Needs: sudo docker; `gh auth token` with write:packages. Prints the image references it pushed.
set -euo pipefail
REPO=$(git rev-parse --show-toplevel); HERE=$(cd "$(dirname "$0")" && pwd)
TAG=${1:-fork-$(git -C "$REPO" rev-parse --short=10 HEAD)}
REG=${REG:-ghcr.io/athreesh}
[ -z "$(git -C "$REPO" status --porcelain -- deploy/operator components/src)" ] || { echo "uncommitted changes under deploy/operator or components/src; commit first" >&2; exit 1; }
# Credentials: no `docker login`. A config holding only a credHelpers entry routes ghcr.io to
# docker-credential-gh-token, which reads the token from gh per request and writes nothing.
CFG=$(mktemp -d); trap 'rm -rf "$CFG"' EXIT
printf '{"credHelpers":{"ghcr.io":"gh-token"}}\n' > "$CFG/config.json"
D=(sudo env "PATH=$HERE:$PATH" "GH_USER=$(id -un)" "GH_LOGIN=$(gh api user -q .login)" docker --config "$CFG")
sudo docker build -q -f "$HERE/Dockerfile.operator" -t "$REG/dynamo-operator:$TAG" "$REPO/deploy/operator"
sudo docker build -q -f "$HERE/Dockerfile.planner" -t "$REG/dynamo-planner:$TAG" "$REPO/components/src/dynamo"
for i in dynamo-operator dynamo-planner; do "${D[@]}" push -q "$REG/$i:$TAG"; done
# Fail if anything fell back to file-backed credentials.
if grep -q '"auths"' "$CFG/config.json" || sudo grep -q 'ghcr.io' /root/.docker/config.json 2>/dev/null; then
  echo "credential written to a Docker config file" >&2; exit 1; fi
for i in dynamo-operator dynamo-planner; do sudo docker inspect --format '{{index .RepoDigests 0}}' "$REG/$i:$TAG"; done
