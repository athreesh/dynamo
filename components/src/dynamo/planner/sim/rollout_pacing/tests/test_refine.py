# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense static refinement (decision D012, adversary finding S005)."""

import numpy as np
import pandas as pd
import pytest

from dynamo.planner.sim.rollout_pacing.engine import Arm, baseline, simulate
from dynamo.planner.sim.rollout_pacing.fleet import FleetConfig
from dynamo.planner.sim.rollout_pacing.planner_driver import PlannerSeries
from dynamo.planner.sim.rollout_pacing.refine import fine_static_arms, winning_shapes

pytestmark = [
    pytest.mark.planner,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
    pytest.mark.unit,
]


def test_fine_grid_fills_the_discovery_gaps():
    names = {(a.max_unavailable, a.max_surge) for a in fine_static_arms(36)}
    assert ("4", "0") in names and ("7", "1") in names and ("15%", "2") in names
    assert ("36", "36") in names
    assert all(not a.paced for a in fine_static_arms(36))


def test_s005_static_budget_equal_to_the_floor_matches_c():
    # Constant forecast 28.75 at utilization 0.8 -> desired 36; floor
    # ceil(28.75 / 0.9) = 32. No spare GPUs, 5-minute startup.
    load = np.full(3 * 8640, 28.75)
    n = 3 * 480
    ones = np.ones(n)
    series = PlannerSeries(
        180.0,
        ones * 28.75,
        ones * 28.75,
        (ones * 36).astype(int),
        (ones * 32).astype(int),
    )
    cfg = FleetConfig(startup_s=300, gpu_cap=36, terminate_s=30, tick_s=10)
    start, window = 86_400.0, 6 * 3600.0
    base = baseline(load, series, cfg, start, window)
    paced = simulate(
        load, series, cfg, Arm("C", "0", "100%", paced=True), start, window, base
    )
    static = simulate(load, series, cfg, Arm("S", "0", "4"), start, window, base)
    assert paced.sla_min == static.sla_min == 0
    assert paced.completion_min == static.completion_min
    assert paced.surge_gpu_h == static.surge_gpu_h


def test_winning_shapes_selects_only_c_star_and_default_wins():
    v = pd.DataFrame(
        [
            dict(
                trace="t",
                replicas=8,
                startup_min=5.0,
                headroom="1",
                utilization=0.8,
                c_label="C*",
                c_beats_b="time",
            ),
            dict(
                trace="t",
                replicas=8,
                startup_min=5.0,
                headroom="1",
                utilization=0.8,
                c_label="C-default",
                c_beats_b="",
            ),
            dict(
                trace="t",
                replicas=16,
                startup_min=5.0,
                headroom="1",
                utilization=0.8,
                c_label="C*spec",
                c_beats_b="gpu",
            ),
        ]
    )
    shapes = winning_shapes(v)
    assert len(shapes) == 1 and shapes.iloc[0].replicas == 8
