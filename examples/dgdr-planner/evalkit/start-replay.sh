#!/usr/bin/env bash
# Start the kit's replay.py inside e2e-client in the background (nohup), against DGD's frontend Service.
# Usage: start-replay.sh DGD TRACE_IN_POD TAG [replay.py options, e.g. --model M --tokenizer M]
#   -> /tmp/TAG-results.jsonl, /tmp/TAG-replay.log, /tmp/TAG.pid in the Pod
set -euo pipefail; source "$(dirname "$0")/env.sh"
apiwait; SVC=$(kr get svc -l nvidia.com/dynamo-graph-deployment-name=$1 -o json | jq -r '.items[] | select(.metadata.name|test("frontend")) | .metadata.name' | head -1)
echo "frontend svc: $SVC"
kx e2e-client -- sh -c "cd /tmp && nohup python3 replay.py $2 http://$SVC:8000 /tmp/$3-results.jsonl ${*:4} > /tmp/$3-replay.log 2>&1 & echo \$! > /tmp/$3.pid; echo started \$! at \$(date -u +%FT%TZ)"
