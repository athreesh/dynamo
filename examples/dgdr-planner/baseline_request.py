#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Add a recipe as the baseline of a DGDR v1beta2 search Request.

The Run evaluates the recipe on the same trace, SLA and budget as the search, reports it in
Run status.baseline, and gives every Candidate a status.delta against it. The recipe's
--max-model-len and RoPE scaling (--hf-overrides) also reach the search, so Candidates keep
the recipe's context window.

  python3 baseline_request.py search.yaml \\
      recipes/qwen3-32b/vllm/cloud-providers/deploy-aws-p5.48xlarge.yaml \\
      --name qwen-baseline-aws --rope-theta 1000000 > request.yaml
  kubectl create --dry-run=server -f request.yaml && kubectl create -f request.yaml

--rope-theta is needed when the recipe's --hf-overrides sets rope_scaling without rope_theta
(read it from the model's config.json). --planner FILE (JSON with PlannerConfig fields) adds
spec.planner, so every Candidate carries a Planner and deploys with autoscaling as is.
Needs only PyYAML.
"""
import argparse
import json
import sys

import yaml


def recipe_dgd(path):
    """The one DynamoGraphDeployment in a recipe file; other documents are ignored."""
    with open(path) as f:
        docs = [d for d in yaml.safe_load_all(f) if d]
    dgds = [d for d in docs if d.get("kind") == "DynamoGraphDeployment"]
    if len(dgds) != 1:
        sys.exit(f"{path}: expected one DynamoGraphDeployment, found {len(dgds)}")
    dgd = dgds[0]
    # Keep only what describes the engine; the operator reads spec.
    return {"apiVersion": dgd["apiVersion"], "kind": dgd["kind"], "spec": dgd["spec"]}


def build(search, dgd, name, baseline_name, rope_theta, planner=None):
    if search.get("kind") != "DynamoGraphDeploymentRequest":
        sys.exit("the search file is not a DynamoGraphDeploymentRequest")
    request = dict(search)
    request["metadata"] = dict(search.get("metadata") or {})
    if name:
        request["metadata"]["name"] = name
    spec = dict(search["spec"])
    baseline = {"name": baseline_name, "dgd": dgd}
    if rope_theta is not None:
        baseline["ropeTheta"] = rope_theta
    spec["baseline"] = baseline
    if planner is not None:
        if not isinstance(planner, dict):
            sys.exit("--planner must hold a JSON object of PlannerConfig fields")
        spec["planner"] = {"config": planner}
    request["spec"] = spec
    return request


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("search", help="DGDR v1beta2 search Request (YAML)")
    parser.add_argument("recipe", help="recipe file holding a DynamoGraphDeployment")
    parser.add_argument(
        "--name", help="metadata.name of the new Request (default: the search's)"
    )
    parser.add_argument(
        "--baseline-name", default="recipe", help="spec.baseline.name (default: recipe)"
    )
    parser.add_argument(
        "--rope-theta", type=float, help="rope_theta when the recipe omits it"
    )
    parser.add_argument(
        "--planner", help="JSON file with PlannerConfig fields; adds spec.planner"
    )
    args = parser.parse_args(argv)
    with open(args.search) as f:
        search = yaml.safe_load(f)
    planner = None
    if args.planner:
        with open(args.planner) as f:
            planner = json.load(f)
    request = build(
        search,
        recipe_dgd(args.recipe),
        args.name,
        args.baseline_name,
        args.rope_theta,
        planner,
    )
    yaml.safe_dump(request, sys.stdout, sort_keys=False)


if __name__ == "__main__":
    main()
