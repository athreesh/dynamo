# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Parity of the Python stepping port with the operator's Go stepping.

Every expected value below is hand-computed from the Go expressions in
``dgd_worker_rollout_reconciler.go`` (and ``dgd_rollout_pacing.go``); the derivation is in each case's comment.
``test_go_source_is_pinned`` fails if those expressions change, which means
the port must be rechecked.
"""

from pathlib import Path

import pytest

from dynamo.planner.sim.rollout_pacing.stepping import (
    ComponentState,
    planner_floor,
    resolve_rolling_update_params,
    rollout_complete,
    step,
)

pytestmark = [
    pytest.mark.planner,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]

S = ComponentState


@pytest.mark.parametrize(
    "desired,surge,unavail,expected",
    [
        (8, None, None, (2, 2)),  # ceil(2.0)=2, floor(2.0)=2
        (10, None, None, (3, 2)),  # ceil(2.5)=3, floor(2.5)=2
        (3, None, None, (1, 0)),  # ceil(0.75)=1, floor(0.75)=0
        (1, "0", "0", (1, 0)),  # 0/0 forces surge=1
        (10, "50%", "0", (5, 0)),
        (4, "bogus", "1", (0, 1)),  # non-int, non-% string: Go drops the error, value 0
        (7, 2, "30%", (2, 2)),  # floor(2.1)=2
        (8, "", "", (2, 2)),  # empty annotation means default
    ],
)
def test_resolve_rolling_update_params(desired, surge, unavail, expected):
    assert resolve_rolling_update_params(desired, surge, unavail) == expected


@pytest.mark.parametrize(
    "name,desired,old,new,surge,unavail,min_serving,expected",
    [
        # T1 static: minAvailable=8-2=6; new has 0 available, so holdOldGeneration:
        # oldTarget=min(10,6)=6 (4 removed). scaleUpBudget=max(0,8+2-10-0)=0.
        ("T1-static", 8, S(10, 10), S(0, 0), "2", "2", None, (6, 0, 6, True)),
        # T1 paced: floor=max(6, min(8, 8+2))=8, oldTarget=min(10,8)=8 (2 removed).
        ("T1-paced", 8, S(10, 10), S(0, 0), "2", "2", 8, (8, 0, 8, True)),
        # Mid-rollout, defaults on 10 -> (3,2): minAvailable=8, maxScaledDown=10-8-0=2,
        # surplus=10-8=2, oldTarget=6-2=4; budget=10+3-6-4=3, newTarget=min(10,7)=7.
        ("mid", 10, S(6, 6), S(4, 4), None, None, None, (4, 7, 8, False)),
        # Starting new replicas: newUnavailable=3, maxScaledDown=max(0,10-8-3)=0 -> old stays 6.
        ("new-unready", 10, S(6, 6), S(4, 1), None, None, None, (6, 7, 8, False)),
        # Old unhealthy, (0,1): minAvailable=9, maxScaledDown=10-9=1, unhealthy=3,
        # surplus=max(0,7-9)=0, oldTarget=8-min(1,3)=7; budget=10-10=0 -> new 2.
        ("old-unhealthy", 10, S(8, 5), S(2, 2), "0", "1", None, (7, 2, 9, False)),
        # Surge-only start: hold keeps old at min(4,4)=4, budget=4+1-4=1 -> new 1.
        ("surge-only-start", 4, S(4, 4), S(0, 0), "1", "0", None, (4, 1, 4, True)),
        # Surge-only next: maxScaledDown=5-4=1, surplus=5-4=1 -> old 3; budget 0 -> new 1.
        ("surge-only-next", 4, S(4, 4), S(1, 1), "1", "0", None, (3, 1, 4, False)),
        # Floor below static floor is ignored: max(6, min(3, 10))=6.
        ("floor-below-static", 8, S(10, 10), S(0, 0), "2", "2", 3, (6, 0, 6, True)),
        # Planner scaled desired up mid-rollout: desired 12 -> (3,3), minAvailable=9;
        # maxScaledDown=10-9-0=1, surplus=10-9=1 -> old 5; budget=12+3-10=5 -> new 9.
        ("desired-up", 12, S(6, 6), S(4, 4), None, None, None, (5, 9, 9, False)),
        # desired 0 does not gate newGenerationServes: no hold. minAvailable=0,
        # maxScaledDown=2, surplus=2 -> old 0; budget=0+1-2=0 -> new min(0,0)=0.
        ("desired-zero", 0, S(2, 2), S(0, 0), None, None, None, (0, 0, 0, False)),
    ],
)
def test_step_matches_go(
    name, desired, old, new, surge, unavail, min_serving, expected
):
    res = step(desired, old, new, surge, unavail, min_serving)
    assert (
        res.old_target,
        res.new_target,
        res.min_available,
        res.hold_old_generation,
    ) == expected, name


def test_t1_paced_removes_at_most_two():
    old = S(10, 10)
    static = step(8, old, S(0, 0), "2", "2")
    paced = step(8, old, S(0, 0), "2", "2", min_serving=8)
    assert old.spec - static.old_target == 4
    assert old.spec - paced.old_target == 2
    assert paced.floor_limited and not static.floor_limited


@pytest.mark.parametrize(
    "min_serving,cap,expected",
    [
        (100, "spec", 5),  # min(100, 4+1)
        (100, "desired", 4),  # min(100, 4)
        (2, "spec", 3),  # below static floor 4-1=3
        (None, "spec", 3),
    ],
)
def test_planner_floor_caps(min_serving, cap, expected):
    assert planner_floor(4, 1, 1, min_serving, cap) == expected


def test_spec_cap_blocks_surge_only_replacement():
    # desired 4, (1,1), all 5 declared replicas ready, floor capped at 4+1=5:
    # surplus=5-5=0, so no old replica can go and the scale-up budget is 0.
    res = step(4, S(4, 4), S(1, 1), "1", "1", min_serving=100, cap="spec")
    assert (res.old_target, res.new_target) == (4, 1)
    # The desired cap (4) leaves one spare: surplus=1 -> old 3.
    res = step(4, S(4, 4), S(1, 1), "1", "1", min_serving=100, cap="desired")
    assert (res.old_target, res.new_target) == (3, 1)


def test_desired_cap_equals_spec_cap_without_surge():
    for cap in ("spec", "desired"):
        assert planner_floor(8, 0, 2, 100, cap) == 8


def test_unknown_cap_rejected():
    with pytest.raises(ValueError):
        planner_floor(4, 1, 1, 4, "nope")


@pytest.mark.parametrize(
    "desired,old_ready,new_ready,done",
    [(4, 0, 4, True), (4, 1, 4, False), (4, 0, 3, False), (4, 0, 5, True)],
)
def test_rollout_complete(desired, old_ready, new_ready, done):
    assert rollout_complete(desired, old_ready, new_ready) is done


GO_DIR = Path(__file__).resolve().parents[7] / "deploy/operator/internal/controller"
# The stepping arithmetic lives in the reconciler, or in rollingStepTargets once
# the Planner floor (dgd_rollout_pacing.go) is present; pin across both.
GO_FILES = [
    GO_DIR / "dgd_worker_rollout_reconciler.go",
    GO_DIR / "dgd_rollout_pacing.go",
]

# The Go expressions this port reproduces. Whitespace-normalized substring match.
PINNED_GO = [
    'surgeValue := intstr.FromString("25%")',
    'unavailValue := intstr.FromString("25%")',
    "surge, _ := intstr.GetScaledValueFromIntOrPercent(&surgeValue, int(desiredReplicas), true)",
    "unavail, _ := intstr.GetScaledValueFromIntOrPercent(&unavailValue, int(desiredReplicas), false)",
    "if surge == 0 && unavail == 0 { surge = 1 }",
    "minAvailable = desired - maxUnavailable",
    "newUnavailable := max(int32(0), newState.Spec-newState.Available)",
    "maxScaledDown := max(int32(0), (oldState.Spec+newState.Spec)-minAvailable-newUnavailable)",
    "oldUnhealthy := max(int32(0), oldState.Spec-oldState.Available)",
    "availableSurplus := max(int32(0), (oldState.Available+newState.Available)-minAvailable)",
    "oldTarget = max(int32(0), oldState.Spec-min(maxScaledDown, oldUnhealthy+availableSurplus))",
    "oldTarget = max(int32(0), min(oldState.Spec, minAvailable))",
    "scaleUpBudget := max(int32(0), desired+maxSurge-oldState.Spec-newState.Spec)",
    "newTarget = min(desired, newState.Spec+scaleUpBudget)",
    "holdOldGeneration := len(retainedOldHashes) > 0 && !newGenerationServes",
    "newReady := newComponent != nil && newComponent.readyReplicas >= desired",
    "oldGone := oldComponent == nil || oldComponent.readyReplicas == 0",
]

# The operator's Planner floor, which planner_floor(cap="desired") ports.
PINNED_FLOOR_GO = [
    "staticFloor := desired - maxUnavailable",
    "pacing.Floor = max(staticFloor, min(decision.MinServing, desired))",
]


def _normalize(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.skipif(
    not GO_FILES[0].exists(), reason="operator source not in this checkout"
)
def test_go_source_is_pinned():
    source = _normalize(" ".join(f.read_text() for f in GO_FILES if f.exists()))
    pinned = PINNED_GO + (PINNED_FLOOR_GO if GO_FILES[1].exists() else [])
    missing = [line for line in pinned if _normalize(line) not in source]
    assert not missing, f"Go stepping changed; re-port stepping.py. Missing: {missing}"
