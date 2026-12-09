#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Evaluation only: the "recipe static" control of a head-to-head. Renders a recipe's
# DynamoGraphDeployment for this cluster with nothing changed except
#   1. the operator's own v1alpha1 -> v1beta1 conversion (the recipe is created once with every
#      replica count at 0, read back as v1beta1 and deleted; no Pods start), and
#   2. the cluster profile, merged by the same apply_cluster_profile the operator applies to
#      Candidates (run in PLANNER_IMAGE with local docker), and
#   3. only the repairs named on the command line, each documented in AGENTS.md's gotchas:
#      --drop-privileged       remove securityContext.privileged (workers sharing a node see all
#                              GPUs and pick the same devices)
#      --drop-nixl-telemetry   remove NIXL_TELEMETRY_* env (fixed port per worker; TP>1 ranks
#                              cannot bind it and their KV transfers fail)
#      --image=IMAGE           every component's main image (a recipe pinned to a release whose
#                              frontend needs NATS cannot run on a platform without it)
#      --runtime-version=V     component runtimeVersionOverride (admission requires it when the
#                              image tag is not a semantic version, e.g. a nightly)
#      --rope-theta=THETA      HF_OVERRIDES rope_scaling rewritten as rope_parameters with rope_theta
#                              (newer vLLM drops rope_theta from the deprecated key; AGENTS.md gotchas)
#      --worker-types          affinity selectors on dynamo-component-type "worker" also match
#                              "prefill" and "decode" (how newer operators label disaggregated
#                              workers; a required affinity on "worker" alone never schedules)
# Writes OUT/recipe-v1beta1.json (converted, before any merge), OUT/dgd.json (to deploy) and
# OUT/recipe.diff (unified diff of the two, also printed).
#
# Usage: recipe_to_dgd.sh RECIPE.yaml NAME OUT [--drop-privileged] [--drop-nixl-telemetry] [--image=IMAGE] [--runtime-version=V] [--rope-theta=THETA] [--worker-types]
# Env: VCKUBE (default /tmp/vc-aws.kubeconfig), CTX (default dgdr-aws), NS (default dgdr),
#      PROFILE (default env/aws-dev-02/cluster-profile.yaml next to this script),
#      PLANNER_IMAGE (default ghcr.io/athreesh/dynamo-planner:fork-9bb446d126)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
RECIPE=$(realpath "$1"); NAME=$2; OUT=$(mkdir -p "$3" && realpath "$3"); shift 3
PROFILE=$(realpath "${PROFILE:-$HERE/env/aws-dev-02/cluster-profile.yaml}")
PLANNER_IMAGE=${PLANNER_IMAGE:-ghcr.io/athreesh/dynamo-planner:fork-9bb446d126}
export KUBECONFIG=${VCKUBE:-/tmp/vc-aws.kubeconfig}
K=(kubectl --context "${CTX:-dgdr-aws}" -n "${NS:-dgdr}")
CONV="$NAME-conv"

# 1. The recipe's DGD document at zero replicas, under a throwaway name.
python3 - "$RECIPE" "$CONV" "$OUT/replicas.json" > "$OUT/zero.json" <<'PY'
import json, sys, yaml
docs = [d for d in yaml.safe_load_all(open(sys.argv[1])) if d and d.get("kind") == "DynamoGraphDeployment"]
if len(docs) != 1:
    sys.exit(f"expected one DynamoGraphDeployment in {sys.argv[1]}, found {len(docs)}")
d = docs[0]
open(sys.argv[3] + ".name", "w").write(d["metadata"]["name"])
d["metadata"] = {"name": sys.argv[2]}
replicas = {}
for name, svc in d["spec"]["services"].items():
    replicas[name] = svc.get("replicas", 1)
    svc["replicas"] = 0
json.dump(replicas, open(sys.argv[3], "w"))
print(json.dumps(d))  # JSON: kubectl reads YAML 1.1, where a bare y is a bool
PY
"${K[@]}" delete dgd "$CONV" --ignore-not-found --wait=true >/dev/null
"${K[@]}" create -f "$OUT/zero.json" >/dev/null
trap '"${K[@]}" delete dgd "$CONV" --ignore-not-found --wait=false >/dev/null' EXIT
"${K[@]}" get dynamographdeployments.v1beta1.nvidia.com "$CONV" -o json > "$OUT/converted-raw.json"
"${K[@]}" delete dgd "$CONV" --wait=true >/dev/null

# 2. Back to the recipe's replica counts, under NAME, without server-set fields.
# Selectors on the recipe's own deployment-name label (podAffinity) follow the rename; a required
# affinity to a name no Pod carries can never be satisfied.
python3 - "$OUT/converted-raw.json" "$OUT/replicas.json" "$NAME" "$(cat "$OUT/replicas.json.name")" > "$OUT/recipe-v1beta1.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); replicas = json.load(open(sys.argv[2]))
LABEL, orig = "nvidia.com/dynamo-graph-deployment-name", sys.argv[4]
def rename(x):
    if isinstance(x, dict):
        if x.get("key") == LABEL and isinstance(x.get("values"), list):
            x["values"] = [sys.argv[3] if v == orig else v for v in x["values"]]
        if isinstance(x.get("matchLabels"), dict) and x["matchLabels"].get(LABEL) == orig:
            x["matchLabels"][LABEL] = sys.argv[3]
        for v in x.values(): rename(v)
    elif isinstance(x, list):
        for v in x: rename(v)
rename(d["spec"])
d.pop("status", None)
d["metadata"] = {"name": sys.argv[3], "namespace": d["metadata"]["namespace"]}
names = set()
for c in d["spec"]["components"]:
    if c["name"] in replicas:
        c["replicas"] = replicas[c["name"]]; names.add(c["name"])
if names != set(replicas):
    sys.exit(f"components {sorted(names)} do not match recipe services {sorted(replicas)}")
print(json.dumps(d, indent=1, sort_keys=True))
PY

# 3. Cluster profile (the operator's merge) and the named repairs.
sudo -n docker run --rm -i --entrypoint python3 -v "$OUT:/out" -v "$PROFILE:/profile.yaml:ro" \
  "$PLANNER_IMAGE" - "$@" <<'PY'
import json, sys, yaml
from dynamo.aisimulate.output.dgd.cluster_profile import apply_cluster_profile
from dynamo.profiler.utils.config import get_main_container_dict
d = json.load(open("/out/recipe-v1beta1.json"))
profile = yaml.safe_load(open("/profile.yaml"))
# A recipe that passes --kv-transfer-config through a shell variable sets the connector in its
# own env; the profile's JSON-arg merge cannot apply and is skipped, said on stderr.
args = " ".join(
    " ".join(get_main_container_dict(c).get("args") or []) for c in d["spec"]["components"]
)
if profile.get("vllm") and '--kv-transfer-config "$' in args:
    print("note: recipe sets --kv-transfer-config from env; profile vllm section not merged",
          file=sys.stderr)
    profile.pop("vllm")
apply_cluster_profile(d, profile, "vllm")
for c in d["spec"]["components"]:
    main = get_main_container_dict(c)
    if "--drop-privileged" in sys.argv[1:]:
        (main.get("securityContext") or {}).pop("privileged", None)
    if "--drop-nixl-telemetry" in sys.argv[1:]:
        main["env"] = [e for e in main.get("env") or [] if not e["name"].startswith("NIXL_TELEMETRY_")]
    for a in sys.argv[1:]:
        if a.startswith("--image="):
            main["image"] = a.split("=", 1)[1]
        if a.startswith("--runtime-version="):  # required for an image without a semver tag
            c["runtimeVersionOverride"] = a.split("=", 1)[1]
        if a.startswith("--rope-theta="):  # deprecated rope_scaling -> rope_parameters
            for e in main.get("env") or []:
                if e["name"] == "HF_OVERRIDES" and "rope_scaling" in e.get("value", ""):
                    o = json.loads(e["value"])
                    o["rope_parameters"] = {**o.pop("rope_scaling"), "rope_theta": float(a.split("=", 1)[1])}
                    e["value"] = json.dumps(o, separators=(",", ":"))
def worker_types(x):
    if isinstance(x, dict):
        if x.get("key") == "nvidia.com/dynamo-component-type" and "worker" in (x.get("values") or []):
            x["values"] = x["values"] + [t for t in ("prefill", "decode") if t not in x["values"]]
        for v in x.values(): worker_types(v)
    elif isinstance(x, list):
        for v in x: worker_types(v)
if "--worker-types" in sys.argv[1:]:
    worker_types(d["spec"])
json.dump(d, open("/out/dgd.json", "w"), indent=1, sort_keys=True)
PY
diff -u "$OUT/recipe-v1beta1.json" "$OUT/dgd.json" > "$OUT/recipe.diff" || true
cat "$OUT/recipe.diff"
