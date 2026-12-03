#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Turn a DGDR v1beta2 Candidate into a DGD with a Planner, as v1beta1 DGDR did.

v1beta2 Requests have no Planner field, and spec.overrides.dgd cannot add a component.
This adds what v1beta1's add_planner_to_config emitted: a Planner component whose
config comes from a ConfigMap, plus scalingAdapter: {} on the workers it scales.

  kubectl get dgdc <candidate> -o json > cand.json
  python3 candidate_to_dgd.py cand.json --name my-model --planner planner.json > my-model.yaml
  kubectl create -f my-model.yaml

planner.json holds your PlannerConfig fields (SLA, budget, scaling switches). The script fills
environment, backend, mode, model_name and namespace from the Candidate unless you set them.
Needs only PyYAML.
"""
import argparse
import copy
import json
import sys

import yaml

CONFIG_DIR = "/workspace/planner_config"  # PLANNER_CONFIG_MOUNT in dgd_generation.py
WORKER_TYPES = {"prefill", "decode", "worker"}


def planner_image(candidate):
    """The Planner ships in the dynamo-planner image of the same build as the runtime."""
    for comp in candidate["spec"]["components"]:
        for c in comp.get("podTemplate", {}).get("spec", {}).get("containers", []):
            image = c.get("image", "")
            for runtime in ("vllm-runtime", "sglang-runtime", "tensorrtllm-runtime"):
                if f"/{runtime}" in image:
                    return image.replace(f"/{runtime}", "/dynamo-planner", 1)
    raise SystemExit("cannot derive the Planner image; pass --image")


def build(candidate, name, namespace, planner, image):
    spec = copy.deepcopy(candidate["spec"])
    comps = spec["components"]
    types = {c.get("type") for c in comps}
    mode = "disagg" if {"prefill", "decode"} <= types else "agg"
    if mode == "agg":
        # Planner scales the single agg worker as "decode" (dgd_generation._is_planner_scalable_worker_component).
        for c in comps:
            if c.get("type") == "worker":
                c["type"] = "decode"
    backend = (candidate.get("status", {}).get("parameters") or {}).get("backend", "vllm")
    model = (candidate.get("status", {}).get("parameters") or {}).get("model_name")
    cfg = {"environment": "kubernetes", "backend": backend, "mode": mode}
    if model:
        cfg["model_name"] = model
    if namespace:
        cfg["namespace"] = namespace
    cfg.update(planner)
    if cfg["mode"] != mode:
        raise SystemExit(f"planner mode {cfg['mode']!r} does not match the Candidate ({mode})")

    if not cfg.get("advisory"):
        for c in comps:
            if c.get("type") in WORKER_TYPES and c.get("type") != "worker":
                # v1beta1 opts in by presence: ScalingAdapter is an empty struct (api/v1beta1/common.go).
                c["scalingAdapter"] = {}

    runtime_version = next((c.get("runtimeVersionOverride") for c in comps if c.get("runtimeVersionOverride")), None)
    cm_name = f"{name}-planner-config"
    planner_comp = {
        "name": "Planner",
        "type": "planner",
        "replicas": 1,
        "podTemplate": {"spec": {
            "containers": [{
                "name": "main",
                "image": image,
                "command": ["python3", "-m", "dynamo.planner"],
                "args": ["--config", f"{CONFIG_DIR}/planner_config.json"],
                "volumeMounts": [{"name": "planner-config", "mountPath": CONFIG_DIR, "readOnly": True}],
            }],
            "volumes": [{"name": "planner-config", "configMap": {"name": cm_name}}],
        }},
    }
    if runtime_version:
        planner_comp["runtimeVersionOverride"] = runtime_version
    spec["components"] = [c for c in comps if c.get("name") != "Planner"] + [planner_comp]

    meta = {"name": name}
    if namespace:
        meta["namespace"] = namespace
    cm = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {**meta, "name": cm_name},
          "data": {"planner_config.json": json.dumps(cfg, indent=2)}}
    dgd = {"apiVersion": "nvidia.com/v1beta1", "kind": "DynamoGraphDeployment", "metadata": meta, "spec": spec}
    return cm, dgd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("candidate", help="kubectl get dgdc <name> -o json output ('-' for stdin)")
    ap.add_argument("--name", required=True, help="DGD name")
    ap.add_argument("--namespace", help="DGD namespace (default: the Candidate's)")
    ap.add_argument("--planner", required=True, help="JSON file with PlannerConfig fields")
    ap.add_argument("--image", help="Planner image (default: derived from the runtime image)")
    a = ap.parse_args()
    candidate = json.load(sys.stdin if a.candidate == "-" else open(a.candidate))
    planner = json.load(open(a.planner))
    namespace = a.namespace or candidate.get("metadata", {}).get("namespace")
    cm, dgd = build(candidate, a.name, namespace, planner, a.image or planner_image(candidate))
    yaml.safe_dump_all([cm, dgd], sys.stdout, sort_keys=False, width=1000)


if __name__ == "__main__":
    main()
