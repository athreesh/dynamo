# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pure-Python port of the operator's DCD rolling-update stepping math.

Source of truth (pinned to ai-dynamo/dynamo a47826e0ca):
``deploy/operator/internal/controller/dgd_worker_rollout_reconciler.go``

* ``resolveRollingUpdateParams`` (~L1427-1450): percentages resolve against
  ``desired``; maxSurge rounds up, maxUnavailable rounds down; 0/0 becomes
  surge=1.
* ``buildRollingUpdateContext`` RollingUpdate branch (~L1600-1620):
  ``minAvailable``, ``maxScaledDown``, ``availableSurplus``, ``oldTarget``,
  the ``holdOldGeneration`` override and ``scaleUpBudget`` / ``newTarget``.
  (Requirements v3 cites L1491-1520; the code has since moved.)
* ``completedWorkerComponents`` (~L656-695): a component is done when new
  ready >= desired and old ready == 0.

The port models one worker component with one old generation, which is the
DCD MVP shape. ``tests/test_stepping_parity.py`` pins the Go source lines so a
change on the Go side fails the parity test instead of silently diverging.

``floor_override`` is the only addition. It implements requirement R2 of the
Planner-guided rollout proposal::

    floor = max(desired - maxUnavailable, min(minServing, desired + maxSurge))

With ``min_serving=None`` the result is identical to today's operator.

``cap="spec"`` uses R2 as written (ceiling ``desired + maxSurge``).
``cap="desired"`` uses ceiling ``desired``. The difference matters: a rollout
completes only when the new generation alone (at most ``desired`` replicas)
holds the floor, so any floor above ``desired`` stalls the tail of the
rollout. At a floor of exactly ``desired + maxSurge`` nothing is ever removed,
because declared replicas never exceed it. A Planner that needs more than
``desired`` should raise ``desired`` instead. With ``maxSurge == 0`` both caps
equal ``desired``, the intended wait-for-a-trough behaviour (scenario S1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

DEFAULT_MAX_SURGE = "25%"
DEFAULT_MAX_UNAVAILABLE = "25%"


@dataclass(frozen=True)
class ComponentState:
    """Mirror of the Go ``dcdComponentState`` (Spec, Available) for one generation."""

    spec: int
    available: int


@dataclass(frozen=True)
class StepResult:
    old_target: int
    new_target: int
    max_surge: int
    max_unavailable: int
    min_available: int
    static_min_available: int
    hold_old_generation: bool

    @property
    def floor_limited(self) -> bool:
        """True when the Planner floor raised minAvailable above the static floor."""
        return self.min_available > self.static_min_available


def _scaled_value(value: str | int, total: int, round_up: bool) -> int:
    """Port of ``intstr.GetScaledValueFromIntOrPercent`` after ``intstr.Parse``.

    ``intstr.Parse`` yields an int when the string is an integer, otherwise a
    string. A string without a trailing ``%`` is an error, which the Go caller
    discards, so the value is 0.
    """
    if isinstance(value, int):
        return value
    text = value.strip()
    try:
        return int(text)
    except ValueError:
        pass
    if not text.endswith("%"):
        return 0
    try:
        percent = int(text[:-1])
    except ValueError:
        return 0
    scaled = float(percent) * float(total) / 100
    return int(math.ceil(scaled) if round_up else math.floor(scaled))


def resolve_rolling_update_params(
    desired: int,
    max_surge: str | int | None = None,
    max_unavailable: str | int | None = None,
) -> tuple[int, int]:
    """Port of ``resolveRollingUpdateParams``. ``None`` means annotation unset."""
    surge = _scaled_value(
        DEFAULT_MAX_SURGE if max_surge in (None, "") else max_surge,  # type: ignore[arg-type]
        desired,
        round_up=True,
    )
    unavail = _scaled_value(
        DEFAULT_MAX_UNAVAILABLE if max_unavailable in (None, "") else max_unavailable,  # type: ignore[arg-type]
        desired,
        round_up=False,
    )
    if surge == 0 and unavail == 0:
        surge = 1
    return surge, unavail


FLOOR_CAPS = ("spec", "desired")


def planner_floor(
    desired: int,
    max_surge: int,
    max_unavailable: int,
    min_serving: int | None,
    cap: str = "spec",
) -> int:
    """Requirement R2: absolute serving floor. ``None`` returns the static floor."""
    if cap not in FLOOR_CAPS:
        raise ValueError(f"unknown floor cap {cap!r}")
    static_floor = desired - max_unavailable
    if min_serving is None:
        return static_floor
    ceiling = desired + max_surge if cap == "spec" else desired
    return max(static_floor, min(min_serving, ceiling))


def step(
    desired: int,
    old: ComponentState,
    new: ComponentState,
    max_surge: str | int | None = None,
    max_unavailable: str | int | None = None,
    min_serving: int | None = None,
    cap: str = "spec",
) -> StepResult:
    """One reconcile of the RollingUpdate branch for a single worker component.

    ``holdOldGeneration`` is derived as the Go code does for one component with
    one old hash: the old hash is retained while it is deployed (Spec > 0), and
    the hold applies while the new generation has no available replica
    (``newGenerationServes`` is false). A component with ``desired == 0`` does
    not gate ``newGenerationServes``.
    """
    surge, unavail = resolve_rolling_update_params(desired, max_surge, max_unavailable)
    static_min = desired - unavail
    min_available = planner_floor(desired, surge, unavail, min_serving, cap)

    new_generation_serves = desired == 0 or new.available > 0
    hold_old_generation = old.spec > 0 and not new_generation_serves

    new_unavailable = max(0, new.spec - new.available)
    max_scaled_down = max(0, (old.spec + new.spec) - min_available - new_unavailable)
    old_unhealthy = max(0, old.spec - old.available)
    available_surplus = max(0, (old.available + new.available) - min_available)
    old_target = max(
        0, old.spec - min(max_scaled_down, old_unhealthy + available_surplus)
    )
    if hold_old_generation:
        old_target = max(0, min(old.spec, min_available))

    scale_up_budget = max(0, desired + surge - old.spec - new.spec)
    new_target = min(desired, new.spec + scale_up_budget)

    return StepResult(
        old_target=old_target,
        new_target=new_target,
        max_surge=surge,
        max_unavailable=unavail,
        min_available=min_available,
        static_min_available=static_min,
        hold_old_generation=hold_old_generation,
    )


def rollout_complete(desired: int, old_ready: int, new_ready: int) -> bool:
    """Port of ``completedWorkerComponents`` for one component."""
    return new_ready >= desired and old_ready == 0
