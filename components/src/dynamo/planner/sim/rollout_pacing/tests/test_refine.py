# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense static refinement (decision D012, adversary findings S005 and S006)."""

import dataclasses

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
    assert winning_shapes(v, ("gpu",)).empty


def _write_runs(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    base = dict(
        trace="diurnal-r3", replicas=8, seed=0, startup_min=5.0, headroom="1", utilization=0.8,
        start_h=0, baseline_sla_min=0.0, induced_sla_min=0.0, completed=1, stall_min=0.0,
        floor_limited_min=0.0, peak_gpus=10, gpu_cap=11,
    )  # fmt: skip
    pd.DataFrame([{**base, **r} for r in rows]).to_csv(directory / "x.csv", index=False)


def test_s006_refined_win_counts_only_if_it_also_won_in_discovery(
    tmp_path, monkeypatch
):
    from dynamo.planner.sim.rollout_pacing import refine

    # One trial per shape keeps the fixture small.
    monkeypatch.setattr(
        refine, "FULL", dataclasses.replace(refine.FULL, seeds=(0,), start_hours=(0,))
    )

    def arm(name, completion, gpu_h):
        return dict(arm=name, sla_min=0.0, completion_min=completion, surge_gpu_h=gpu_h)

    # Discovery: C-default (30 min, 1.0 GPU-h) loses to B "S u=0 s=1" (20 min, 1.0 GPU-h) on time.
    # C* wins on time (10 min) so the shape gets refined.
    _write_runs(
        tmp_path / "runs",
        [
            arm("S u=0 s=1", 20, 1.0),
            arm("S u=25% s=25%", 25, 2.0),
            arm("C u=25% s=25% cap=desired", 30, 1.0),
            arm("C u=100% s=100% cap=desired", 10, 1.0),
            arm("C u=100% s=100% cap=spec", 10, 1.0),
        ],
    )
    # Refinement finds a faster static (15 min) that spends more GPU-h (3.0).
    _write_runs(tmp_path / "runs_refine", [arm("F u=3 s=8", 15, 3.0)])
    rv = refine.refined_verdicts(tmp_path).set_index(["metric", "c_label"])
    default = rv.loc[("raw", "C-default")]
    assert default.refined_verdict == "gpu"  # beats the new B on GPU-h...
    assert not default.survives  # ...but it lost in discovery, so it does not count
    star = rv.loc[("raw", "C*")]
    assert star.survives and star.refined_verdict == "time"
    assert bool(default.dominated_by_union)  # S u=0 s=1 is faster at the same GPU-h


def test_s007_gpu_only_rows_do_not_survive_a_time_and_sla_refinement(
    tmp_path, monkeypatch
):
    from dynamo.planner.sim.rollout_pacing import refine

    monkeypatch.setattr(
        refine, "FULL", dataclasses.replace(refine.FULL, seeds=(0,), start_hours=(0,))
    )

    def arm(name, completion, gpu_h):
        return dict(arm=name, sla_min=0.0, completion_min=completion, surge_gpu_h=gpu_h)

    # C* wins on time (so the shape is refined); C-default only wins on GPU-h.
    _write_runs(
        tmp_path / "runs",
        [
            arm("S u=0 s=1", 20, 1.0),
            arm("S u=25% s=25%", 25, 2.0),
            arm("C u=25% s=25% cap=desired", 20, 0.5),
            arm("C u=100% s=100% cap=desired", 10, 1.0),
            arm("C u=100% s=100% cap=spec", 10, 1.0),
        ],
    )
    _write_runs(tmp_path / "runs_refine", [arm("F u=1 s=1", 20, 1.0)])
    rv = refine.refined_verdicts(tmp_path).set_index(["metric", "c_label"])
    assert rv.loc[("raw", "C-default")].refined_verdict == "gpu"
    assert not rv.loc[("raw", "C-default")].survives
    assert rv.loc[("raw", "C*")].survives
    with_gpu = refine.refined_verdicts(tmp_path, ("time", "gpu", "sla")).set_index(
        ["metric", "c_label"]
    )
    assert with_gpu.loc[("raw", "C-default")].survives
