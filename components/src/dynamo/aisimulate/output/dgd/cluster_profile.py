# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge a platform cluster profile into a rendered DGD.

A cluster profile holds what a Candidate needs to run on one cluster but what the
search does not decide: fabric (RDMA devices, env, capabilities, KV transport),
model cache volumes, shared memory and tolerations. The platform owns it, so every
Candidate a Run emits deploys unchanged on that cluster.

Shape (all sections optional)::

    all:       # every component
      env: [...]; volumes: [...]; volumeMounts: [...]; tolerations: [...]
      initContainers: [...]   # e.g. prepare a node-local compile cache directory
      resources: {limits: {...}, requests: {...}}; securityContext: {...}
      resourcesPerGpu: {limits: {...}, requests: {...}}   # times the container's GPU count
    workers:   # worker, prefill and decode components; same fields as ``all``
    frontend:  # frontend components; same fields as ``all`` (e.g. request-trace
               # recording: DYN_REQUEST_TRACE* env and a trace volume)
    vllm:
      kvConnectorExtraConfig: {...}   # merged into --kv-transfer-config
    planner:
      scaleUpLeadSeconds: 540   # measured pull + load + init of one replica; the
                                # default scale_up_lead_seconds of Candidate Planners
    capacity:
      gpusPerNode: 8   # GPUs on this cluster's largest GPU node; written to each Candidate
                       # as nvidia.com/dgdr-node-gpus so preflight can check GPU fit where
                       # the operator cannot see nodes (e.g. a vcluster without node sync)

Merging only adds: values the Candidate already sets (its GPU count, an env var,
a volume of the same name) win, so a profile cannot change what was evaluated.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

_WORKER_TYPES = frozenset({"worker", "prefill", "decode"})
_POD_FIELDS = frozenset(
    {
        "env",
        "volumes",
        "volumeMounts",
        "tolerations",
        "initContainers",
        "resources",
        "resourcesPerGpu",
        "securityContext",
        "annotations",
    }
)
_GPU_RESOURCE = "nvidia.com/gpu"
_QUANTITY = re.compile(r"^([0-9]+)([KMGT]i)?$")
_KV_TRANSFER_ARG = "--kv-transfer-config"
NODE_GPUS_ANNOTATION = "nvidia.com/dgdr-node-gpus"


class ClusterProfileError(ValueError):
    """The cluster profile is malformed or cannot be applied."""


def validate_cluster_profile(profile: Any) -> dict[str, Any]:
    """Return the profile after checking its shape."""
    if not isinstance(profile, dict):
        raise ClusterProfileError("cluster profile must be an object")
    unknown = set(profile) - {
        "all",
        "workers",
        "frontend",
        "vllm",
        "planner",
        "capacity",
    }
    if unknown:
        raise ClusterProfileError(
            f"unknown cluster profile sections: {sorted(unknown)}"
        )
    for section in ("all", "workers", "frontend"):
        patch = profile.get(section, {})
        if not isinstance(patch, dict):
            raise ClusterProfileError(f"cluster profile {section} must be an object")
        unknown = set(patch) - _POD_FIELDS
        if unknown:
            raise ClusterProfileError(
                f"unknown cluster profile {section} fields: {sorted(unknown)}"
            )
        annotations = patch.get("annotations", {})
        if not isinstance(annotations, dict) or not all(
            isinstance(v, str) for v in annotations.values()
        ):
            raise ClusterProfileError(
                f"cluster profile {section}.annotations must map names to strings"
            )
        for key in (
            "env",
            "volumes",
            "volumeMounts",
            "tolerations",
            "initContainers",
        ):
            if not isinstance(patch.get(key, []), list):
                raise ClusterProfileError(
                    f"cluster profile {section}.{key} must be a list"
                )
    vllm = profile.get("vllm", {})
    if not isinstance(vllm, dict) or not isinstance(
        vllm.get("kvConnectorExtraConfig", {}), dict
    ):
        raise ClusterProfileError(
            "cluster profile vllm.kvConnectorExtraConfig must be an object"
        )
    planner = profile.get("planner", {})
    if not isinstance(planner, dict) or set(planner) - {"scaleUpLeadSeconds"}:
        raise ClusterProfileError(
            "cluster profile planner must be an object with scaleUpLeadSeconds only"
        )
    lead = planner.get("scaleUpLeadSeconds", 0)
    if isinstance(lead, bool) or not isinstance(lead, (int, float)) or lead < 0:
        raise ClusterProfileError(
            "cluster profile planner.scaleUpLeadSeconds must be a number >= 0"
        )
    capacity = profile.get("capacity", {})
    gpus = capacity.get("gpusPerNode", 1) if isinstance(capacity, dict) else None
    if (
        not isinstance(capacity, dict)
        or set(capacity) - {"gpusPerNode"}
        or isinstance(gpus, bool)
        or not isinstance(gpus, int)
        or gpus < 1
    ):
        raise ClusterProfileError(
            "cluster profile capacity must be an object with gpusPerNode, an integer >= 1"
        )
    return profile


def planner_defaults(profile: dict[str, Any] | None) -> dict[str, Any]:
    """PlannerConfig defaults the cluster profile supplies to every Candidate."""
    lead = ((profile or {}).get("planner") or {}).get("scaleUpLeadSeconds")
    return {} if lead is None else {"scale_up_lead_seconds": lead}


def _add_named(items: list | None, additions: list, key: str) -> list:
    result = list(items or [])
    present = {item.get(key) for item in result if isinstance(item, dict)}
    for item in additions:
        if isinstance(item, dict) and item.get(key) not in present:
            result.append(copy.deepcopy(item))
            present.add(item.get(key))
    return result


def _add_unique(items: list | None, additions: list) -> list:
    result = list(items or [])
    for item in additions:
        if item not in result:
            result.append(copy.deepcopy(item))
    return result


def _fill(target: dict, additions: dict) -> dict:
    """Recursively add keys missing from target; lists of scalars are unioned."""
    for key, value in additions.items():
        if key not in target:
            target[key] = copy.deepcopy(value)
        elif isinstance(target[key], dict) and isinstance(value, dict):
            _fill(target[key], value)
        elif isinstance(target[key], list) and isinstance(value, list):
            target[key] = _add_unique(target[key], value)
    return target


def _scale_quantity(value: Any, gpus: int) -> str:
    match = _QUANTITY.match(str(value))
    if match is None:
        raise ClusterProfileError(
            f"resourcesPerGpu value {value!r} must be an integer with an optional Ki/Mi/Gi/Ti suffix"
        )
    return f"{int(match.group(1)) * gpus}{match.group(2) or ''}"


def _per_gpu_resources(container: dict, per_gpu: dict) -> dict:
    resources = container.get("resources") or {}
    gpus = (resources.get("limits") or {}).get(_GPU_RESOURCE) or (
        resources.get("requests") or {}
    ).get(_GPU_RESOURCE)
    if gpus is None:
        return {}
    try:
        gpus = int(gpus)
    except (TypeError, ValueError) as exc:
        raise ClusterProfileError(
            f"container GPU count {gpus!r} is not an integer"
        ) from exc
    return {
        section: {key: _scale_quantity(value, gpus) for key, value in values.items()}
        for section, values in per_gpu.items()
        if isinstance(values, dict)
    }


def _apply_pod_patch(component: dict, container: dict, patch: dict) -> None:
    pod_spec = component.setdefault("podTemplate", {}).setdefault("spec", {})
    if patch.get("annotations"):
        metadata = component["podTemplate"].setdefault("metadata", {})
        metadata["annotations"] = _fill(
            metadata.get("annotations") or {}, patch["annotations"]
        )
    if patch.get("env"):
        container["env"] = _add_named(container.get("env"), patch["env"], "name")
    if patch.get("volumeMounts"):
        container["volumeMounts"] = _add_named(
            container.get("volumeMounts"), patch["volumeMounts"], "mountPath"
        )
    if patch.get("volumes"):
        pod_spec["volumes"] = _add_named(
            pod_spec.get("volumes"), patch["volumes"], "name"
        )
    if patch.get("initContainers"):
        pod_spec["initContainers"] = _add_named(
            pod_spec.get("initContainers"), patch["initContainers"], "name"
        )
    if patch.get("tolerations"):
        pod_spec["tolerations"] = _add_unique(
            pod_spec.get("tolerations"), patch["tolerations"]
        )
    if patch.get("resourcesPerGpu"):
        scaled = _per_gpu_resources(container, patch["resourcesPerGpu"])
        if scaled:
            container["resources"] = _fill(container.get("resources") or {}, scaled)
    for key in ("resources", "securityContext"):
        if patch.get(key):
            container[key] = _fill(container.get(key) or {}, patch[key])


def _merge_kv_transfer(args: list[str], extra: dict) -> list[str]:
    if _KV_TRANSFER_ARG not in args:
        return args
    index = args.index(_KV_TRANSFER_ARG) + 1
    if index >= len(args):
        raise ClusterProfileError(f"{_KV_TRANSFER_ARG} has no value")
    try:
        config = json.loads(args[index])
    except json.JSONDecodeError as exc:
        raise ClusterProfileError(f"{_KV_TRANSFER_ARG} is not JSON: {exc}") from exc
    config["kv_connector_extra_config"] = _fill(
        config.get("kv_connector_extra_config") or {}, extra
    )
    args = list(args)
    args[index] = json.dumps(config, separators=(",", ":"))
    return args


def apply_cluster_profile(
    dgd: dict[str, Any], profile: dict[str, Any], backend: str
) -> None:
    """Merge the profile into every component of one rendered DGD in place."""
    from dynamo.profiler.utils.config import break_arguments, get_main_container_dict

    validate_cluster_profile(profile)
    extra = (profile.get("vllm") or {}).get("kvConnectorExtraConfig") or {}
    gpus = (profile.get("capacity") or {}).get("gpusPerNode")
    if gpus is not None:
        metadata = dgd.setdefault("metadata", {})
        annotations = metadata.get("annotations") or {}
        metadata["annotations"] = {**annotations, NODE_GPUS_ANNOTATION: str(gpus)}
    for component in dgd.get("spec", {}).get("components", []):
        if not isinstance(component, dict):
            continue
        container = get_main_container_dict(component)
        if container is None:
            raise ClusterProfileError(
                f"component {component.get('name')!r} has no main container"
            )
        _apply_pod_patch(component, container, profile.get("all") or {})
        if component.get("type") == "frontend":
            _apply_pod_patch(component, container, profile.get("frontend") or {})
        if component.get("type") not in _WORKER_TYPES:
            continue
        _apply_pod_patch(component, container, profile.get("workers") or {})
        if backend == "vllm" and extra:
            container["args"] = _merge_kv_transfer(
                break_arguments(container.get("args") or []), extra
            )
