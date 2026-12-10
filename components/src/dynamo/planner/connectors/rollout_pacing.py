# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish Planner's availability floor for operator-paced rolling updates.

While a DGD opted into ``nvidia.com/rollout-pacing: planner`` has a rolling
update in progress, Planner writes ``minServing`` for each scaled worker
component to that component's DGDSA. The operator keeps at least
``min(minServing, desired)`` replicas available while it replaces old ones,
and falls back to its static floor when the decision is stale, expired, or
for another DGD generation. Writes are compare-and-swap on the DGDSA's
``resourceVersion``, as with the writer fence.
"""

import json
import logging
import math
from collections.abc import Callable, Mapping
from datetime import datetime, timedelta, timezone
from typing import Protocol

from kubernetes.client import ApiException

ROLLOUT_PACING_ANNOTATION = "nvidia.com/rollout-pacing"
ROLLOUT_PACING_PLANNER = "planner"
ROLLOUT_PACING_DECISION_ANNOTATION = "nvidia.com/rollout-pacing-decision"
# Share of a replica's capacity the floor plans to use, set on the DGD.
ROLLOUT_PACING_FLOOR_UTILIZATION_ANNOTATION = (
    "nvidia.com/rollout-pacing-floor-utilization"
)
DEFAULT_FLOOR_UTILIZATION = 0.9
# A decision outlives two missed Planner intervals before the operator ignores it.
DECISION_LIFETIME_INTERVALS = 3
CAS_ATTEMPTS = 3
# A failed JSON-patch resourceVersion test is 422; an optimistic-lock conflict is 409.
CAS_CONFLICT_STATUSES = frozenset({409, 422})

logger = logging.getLogger(__name__)


class ScalingAdapterAPI(Protocol):
    def get_graph_deployment(self, graph_deployment_name: str) -> dict:
        ...

    def get_service_scaling_adapter(
        self, graph_deployment_name: str, service_name: str
    ) -> dict:
        ...

    def patch_scaling_adapter_annotation(
        self,
        graph_deployment_name: str,
        service_name: str,
        key: str,
        value: str,
        *,
        adapter: Mapping,
    ) -> None:
        ...


def paced_rollout_generation(deployment: Mapping) -> int | None:
    """Return the DGD generation a decision binds to, or None when Planner
    must not publish: the DGD has not opted in or no rollout is InProgress."""
    metadata = deployment.get("metadata") or {}
    annotations = metadata.get("annotations") or {}
    if annotations.get(ROLLOUT_PACING_ANNOTATION) != ROLLOUT_PACING_PLANNER:
        return None
    rolling = (deployment.get("status") or {}).get("rollingUpdate") or {}
    if rolling.get("phase") != "InProgress":
        return None
    generation = metadata.get("generation")
    return generation if isinstance(generation, int) else None


def floor_utilization(deployment: Mapping) -> float:
    """Return the DGD's floor utilization in (0, 1], or the default when the
    annotation is absent or invalid."""
    annotations = (deployment.get("metadata") or {}).get("annotations") or {}
    raw = annotations.get(ROLLOUT_PACING_FLOOR_UTILIZATION_ANNOTATION)
    try:
        value = DEFAULT_FLOOR_UTILIZATION if raw is None else float(raw)
    except (TypeError, ValueError):
        value = math.nan
    if not 0 < value <= 1:
        logger.warning("Ignoring floor utilization %r: not in (0, 1]", raw)
        return DEFAULT_FLOOR_UTILIZATION
    return value


def decision_payload(
    min_serving: float, generation: int, now: datetime, interval_s: float, writer: str
) -> str:
    """Serialize one decision as the operator's rolloutPacingDecision JSON."""
    expires = now + timedelta(seconds=DECISION_LIFETIME_INTERVALS * interval_s)
    return json.dumps(
        {
            "minServing": math.ceil(min(min_serving, 2**31 - 1)),  # the wire is int32
            "dgdGeneration": generation,
            "expiresAt": expires.astimezone(timezone.utc).strftime(
                "%Y-%m-%dT%H:%M:%SZ"
            ),
            "writer": writer,
        },
        separators=(",", ":"),
    )


def publish_rollout_floors(
    api: ScalingAdapterAPI,
    graph_deployment_name: str,
    floors: Mapping[str, float],
    generation: int,
    interval_s: float,
    writer: str,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> list[str]:
    """Write a decision to each named component's DGDSA; return those written.

    ``floors`` were computed against DGD ``generation``, and every decision is
    bound to it. Each attempt rereads the DGD and stops publishing if the
    generation changed or the paced rollout ended, since a floor computed for
    one spec must never be relabeled for another. A CAS conflict (409, or 422
    when the resourceVersion test fails) retries with a fresh adapter read.
    """
    published: list[str] = []
    for component, floor in floors.items():
        for attempt in range(CAS_ATTEMPTS):
            deployment = api.get_graph_deployment(graph_deployment_name)
            if paced_rollout_generation(deployment) != generation:
                return published
            adapter = api.get_service_scaling_adapter(graph_deployment_name, component)
            payload = decision_payload(floor, generation, now(), interval_s, writer)
            try:
                api.patch_scaling_adapter_annotation(
                    graph_deployment_name,
                    component,
                    ROLLOUT_PACING_DECISION_ANNOTATION,
                    payload,
                    adapter=adapter,
                )
            except ApiException as error:
                if error.status in CAS_CONFLICT_STATUSES and attempt < CAS_ATTEMPTS - 1:
                    continue
                raise
            logger.info(
                "Published rollout floor %s for %s at DGD generation %s",
                floor,
                component,
                generation,
            )
            published.append(component)
            break
    return published
