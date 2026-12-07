# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Add a Planner to a rendered Candidate DGD.

The Request's ``planner`` section (lowered into ``dgdr_run.planner`` by the operator) holds
PlannerConfig fields and the Planner image of the platform. Every Candidate then carries a
Planner component whose config is inline (``--config <json>``), so the Candidate deploys as is,
with no ConfigMap to create first, and its workers opt into scaling (``scalingAdapter``).
"""

from __future__ import annotations

import json
from typing import Any, Mapping


class PlannerError(ValueError):
    """The planner section cannot be applied to a Candidate."""


PLANNER_COMPONENT = "Planner"


def validate_planner(planner: Any) -> dict[str, Any]:
    """Check the shape of ``dgdr_run.planner``: {image: str, config: object}."""
    if not isinstance(planner, dict):
        raise PlannerError("planner must be an object")
    unknown = sorted(set(planner) - {"image", "config"})
    if unknown:
        raise PlannerError(f"planner has unknown fields: {', '.join(unknown)}")
    image = planner.get("image")
    if not isinstance(image, str) or not image.strip():
        raise PlannerError("planner.image must be a nonempty string")
    config = planner.get("config", {})
    if not isinstance(config, dict):
        raise PlannerError("planner.config must be an object")
    return planner


def _check_keys(config: Mapping[str, Any]) -> None:
    from dynamo.planner.config.planner_config import PlannerConfig

    known = set(PlannerConfig.model_fields) | {
        f.alias for f in PlannerConfig.model_fields.values() if f.alias
    }
    unknown = sorted(set(config) - known)
    if unknown:
        # PlannerConfig ignores unknown keys, so a misspelled field would silently do nothing.
        raise PlannerError(f"unknown planner config fields: {', '.join(unknown)}")


def check_planner_config(planner: Mapping[str, Any]) -> None:
    """Validate the Request's PlannerConfig fields once, before any Candidate exists.

    Some settings depend on the mode (load thresholds for prefill exist only in disagg).
    Without an explicit mode the Candidate's mode is not known yet, so the config must
    be valid for at least one mode a Candidate can have; each Candidate is checked
    against its own mode later."""
    from pydantic import ValidationError

    from dynamo.planner.config.planner_config import PlannerConfig

    config = planner.get("config") or {}
    _check_keys(config)
    modes = [config["mode"]] if "mode" in config else ["agg", "disagg"]
    errors = []
    for mode in modes:
        try:
            PlannerConfig.model_validate(
                {"environment": "kubernetes", "mode": mode, **config}
            )
            return
        except ValidationError as exc:
            errors.append(f"{mode}: {exc}")
    raise PlannerError(f"invalid planner config: {'; '.join(errors)}")


# Candidate role keys of forward_pass_estimators -> Planner worker types.
_RUNTIME_OWNED = {"systems_paths", "kv_block_size", "nextn"}
_ESTIMATOR_WORKER_TYPES = {
    "agg": "aggregated",
    "prefill": "prefill",
    "decode": "decode",
}


def seeded_perf_model(candidate: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """The Candidate's simulated perf model as a Planner ``ais_perf_model``.

    The search scored the Candidate with one forward-pass estimator per worker
    role; giving the Planner the same configs lets its first decision use them
    instead of waiting for live samples. ``systems_paths`` is dropped: it names
    folders of the search image, and the Planner image resolves its own. The
    fields the worker runtime reports (KV block size, speculative depth) are
    dropped too, so a worker override applied after rendering cannot conflict
    with the seed; the Planner fills them from the worker's capabilities.
    """
    estimators = candidate.get("forward_pass_estimators")
    if not isinstance(estimators, Mapping):
        return None
    entries = []
    for role, worker_type in _ESTIMATOR_WORKER_TYPES.items():
        estimator = estimators.get(role)
        config = estimator.get("config") if isinstance(estimator, Mapping) else None
        if not isinstance(config, Mapping):
            continue
        entry = {k: v for k, v in config.items() if k not in _RUNTIME_OWNED}
        entry["worker_type"] = worker_type
        entries.append(entry)
    return entries or None


def _mode(components: list[Any]) -> str:
    types = {c.get("type") for c in components if isinstance(c, dict)}
    return "disagg" if {"prefill", "decode"} <= types else "agg"


def planner_config(
    planner: Mapping[str, Any], candidate: Mapping[str, Any], mode: str
) -> dict[str, Any]:
    """The Planner's config for one Candidate: its backend, mode, model and simulated perf
    model, then the Request's fields. A Request mode that disagrees with the Candidate is an
    error."""
    from pydantic import ValidationError

    from dynamo.planner.config.planner_config import PlannerConfig

    fields: dict[str, Any] = {"environment": "kubernetes", "mode": mode}
    if candidate.get("backend"):
        fields["backend"] = candidate["backend"]
    if candidate.get("model_name"):
        fields["model_name"] = candidate["model_name"]
    _check_keys(planner.get("config") or {})
    seeded = seeded_perf_model(candidate)
    if seeded is not None:
        fields["ais_perf_model"] = seeded
    # A Request's own ais_perf_model replaces the Candidate's.
    fields.update(planner.get("config") or {})
    if fields["mode"] != mode:
        raise PlannerError(
            f"planner mode {fields['mode']!r} does not match the Candidate ({mode})"
        )
    try:
        PlannerConfig.model_validate(fields)
    except ValidationError as exc:
        raise PlannerError(f"invalid planner config: {exc}") from exc
    return fields


def apply_planner(
    dgd: dict[str, Any], planner: Mapping[str, Any], candidate: Mapping[str, Any]
) -> None:
    """Add the Planner component and scaling adapters to one rendered DGD in place."""
    from dynamo.planner.config.planner_config import PlannerConfig
    from dynamo.profiler.utils.config import (
        DgdPlannerComponentConfig,
        get_main_container_dict,
    )
    from dynamo.profiler.utils.dgd_generation import (
        enable_planner_worker_scaling_adapters,
    )

    validate_planner(planner)
    components = dgd.get("spec", {}).get("components")
    if not isinstance(components, list):
        raise PlannerError("rendered DGD has no components")
    if any(
        isinstance(c, dict)
        and (c.get("type") == "planner" or c.get("name") == PLANNER_COMPONENT)
        for c in components
    ):
        raise PlannerError("rendered DGD already has a Planner component")
    fields = planner_config(planner, candidate, _mode(components))
    enable_planner_worker_scaling_adapters(dgd, PlannerConfig.model_validate(fields))
    for c in components:
        # The helper writes the v1alpha1 form {enabled: true}; in nvidia.com/v1beta1 the
        # adapter is an empty struct that opts in by presence (strict decoding rejects enabled).
        if isinstance(c, dict) and isinstance(c.get("scalingAdapter"), dict):
            if c["scalingAdapter"].pop("enabled", True):
                c["scalingAdapter"] = {}
            else:
                del c["scalingAdapter"]

    component = DgdPlannerComponentConfig().model_dump(exclude_unset=False)
    container = get_main_container_dict(component)
    if container is None:
        raise PlannerError("Planner component template has no main container")
    container["image"] = planner["image"]
    container["args"] = ["--config", json.dumps(fields, separators=(",", ":"))]
    version = next(
        (
            c.get("runtimeVersionOverride")
            for c in components
            if isinstance(c, dict) and c.get("runtimeVersionOverride")
        ),
        None,
    )
    if version:
        component["runtimeVersionOverride"] = version
    components.append(component)
