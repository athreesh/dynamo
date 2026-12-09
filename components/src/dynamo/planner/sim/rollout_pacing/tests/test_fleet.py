# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replica lifecycle and end-to-end rollout behaviour of the tick loop."""

import pytest

from dynamo.planner.sim.rollout_pacing.fleet import (
    PENDING,
    READY,
    STARTING,
    TERMINATING,
    Fleet,
    FleetConfig,
    run_rollout,
)

pytestmark = [
    pytest.mark.planner,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]


def test_startup_and_gpu_cap():
    fleet = Fleet.steady(FleetConfig(startup_s=60, gpu_cap=3), "old", 2)
    fleet.scale("new", 2, now=0)
    fleet.advance(0)
    states = sorted(r.state for r in fleet.replicas if r.gen == "new")
    assert states == [PENDING, STARTING]  # only one free GPU slot
    fleet.advance(59)
    assert fleet.ready("new") == 0
    fleet.advance(60)
    assert fleet.ready("new") == 1


def test_scale_down_prefers_pending_then_starting():
    fleet = Fleet.steady(FleetConfig(startup_s=60, gpu_cap=3), "new", 2)
    fleet.scale("new", 4, now=0)
    fleet.advance(0)  # one starts, one pending
    fleet.scale("new", 2, now=1)
    assert [r.state for r in fleet.replicas] == [READY, READY, TERMINATING]


def test_terminating_holds_gpu_until_gone():
    fleet = Fleet.steady(FleetConfig(startup_s=0, gpu_cap=2, terminate_s=30), "old", 2)
    fleet.scale("old", 1, now=0)
    fleet.scale("new", 1, now=0)
    fleet.advance(0)
    assert fleet.state("new").spec == 1 and fleet.holding_gpus() == 2
    fleet.advance(30)
    assert fleet.holding_gpus() == 2  # terminated slot freed and new scheduled
    assert [r.state for r in fleet.replicas if r.gen == "new"] == [STARTING]
    fleet.advance(30)
    assert fleet.ready("new") == 1


def _const(n):
    return lambda _t: n


def test_default_rollout_completes_and_respects_static_floor():
    cfg = FleetConfig(startup_s=120, tick_s=10)
    fleet = Fleet.steady(cfg, "old", 8)
    run = run_rollout(fleet, 0, 3600, _const(8))
    assert run.completed_at is not None
    # 25%/25% on 8 -> floor 6, surge 2: ready never below 6, declared never above 10.
    assert min(s.old_ready + s.new_ready for s in run.samples) >= 6
    assert max(s.old_spec + s.new_spec for s in run.samples) <= 10


def test_no_headroom_surge_only_stalls_until_spare_gpu():
    cfg = FleetConfig(startup_s=60, gpu_cap=4, tick_s=10)
    fleet = Fleet.steady(cfg, "old", 4)
    run = run_rollout(fleet, 0, 600, _const(4), max_surge="1", max_unavailable="0")
    # The surge replica can never schedule and old is held at the floor: stall.
    assert run.completed_at is None
    assert all(s.new_ready == 0 for s in run.samples)


def test_floor_slows_but_does_not_block_with_desired_cap():
    cfg = FleetConfig(startup_s=60, tick_s=10)
    static = run_rollout(Fleet.steady(cfg, "old", 8), 0, 7200, _const(8), "2", "2")
    paced = run_rollout(
        Fleet.steady(cfg, "old", 8),
        0,
        7200,
        _const(8),
        "2",
        "2",
        lambda _t: 100,
        floor_cap="desired",
    )
    assert static.completed_at is not None and paced.completed_at is not None
    assert paced.completed_at > static.completed_at
    assert (
        min(s.old_ready + s.new_ready for s in paced.samples) >= 8
    )  # floor capped at desired


@pytest.mark.parametrize("min_serving", [100, 10, 9])
def test_spec_cap_stalls_whenever_min_serving_exceeds_desired(min_serving):
    cfg = FleetConfig(startup_s=60, tick_s=10)
    run = run_rollout(
        Fleet.steady(cfg, "old", 8),
        0,
        3600,
        _const(8),
        "2",
        "2",
        lambda _t: min_serving,
        floor_cap="spec",
    )
    assert run.completed_at is None
    # Stalls with old replicas still serving; the floor is held.
    assert run.samples[-1].old_ready > 0


def test_completion_waits_for_old_replicas_to_release_gpus():
    # S001 regression: desired 2, surge 2, maxUnavailable 0, startup 10s,
    # termination 60s. New replicas are ready at t=10, so old ones start
    # terminating at t=10 and hold GPUs until t=70.
    cfg = FleetConfig(startup_s=10, terminate_s=60, tick_s=10)
    run = run_rollout(Fleet.steady(cfg, "old", 2), 0, 600, _const(2), "2", "0")
    assert run.serving_complete_at == 20
    assert run.completed_at == 70
    assert [s.gpus for s in run.samples if s.t >= 20] == [4] * 5
