#!/usr/bin/env bash
# Step 5 export (the skill's jq), then an optional jq filter file (used only for the control).
# Usage: export-dgd.sh CANDIDATE DGD_NAME [FILTER.jq] > dgd.json
set -euo pipefail; source "$(dirname "$0")/env.sh"
F=${3:-}
k get dgdc "$1" -o json | jq --arg n "$2" '{apiVersion: "nvidia.com/v1beta1", kind: "DynamoGraphDeployment",
  metadata: {name: $n, namespace: .metadata.namespace}, spec: .spec}' | if [ -n "$F" ]; then jq -f "$F"; else cat; fi
