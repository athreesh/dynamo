# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One rollout of one arm on one trace, plus its metrics (decisions D006/D007).

Every arm is measured over the same fixed window ``[start, start + window_s]``:
the rollout runs until it completes, then the fleet runs in steady
Planner-scaled operation until the window ends. Planner's desired count may
rise but not fall while the rollout is in progress (the rollout-phase
scale-down block in ``connectors/kubernetes.py``); afterwards it follows the
forecast again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .fleet import Fleet, FleetConfig, run_rollout
from .planner_driver import PlannerSeries


@dataclass(frozen=True)
class Arm:
    name: str
    max_surge: str
    max_unavailable: str
    paced: bool = False
    floor_cap: str = "desired"


@dataclass(frozen=True)
class Result:
    sla_min: float  # raw minutes with load > ready over the common window
    baseline_sla_min: float  # same window, no rollout
    induced_sla_min: float  # minutes the arm breaches and the baseline does not (D010)
    completion_min: float  # completed_at - start; window length if incomplete
    completed: bool
    stall_min: float  # targets unchanged and no new replica starting
    floor_limited_min: float
    surge_gpu_h: float  # integral of max(0, GPUs held - desired) during the rollout
    peak_gpus: int


def _steady(
    fleet: Fleet, gen: str, ticks: np.ndarray, desired: np.ndarray
) -> np.ndarray:
    """Scale ``gen`` to Planner's desired count each tick; return ready counts."""
    ready = np.zeros(len(ticks), dtype=int)
    for i, t in enumerate(ticks):
        fleet.advance(float(t))
        fleet.scale(gen, int(desired[i]), float(t))
        fleet.advance(float(t))
        ready[i] = fleet.ready()
    return ready


def baseline(
    load: np.ndarray,
    series: PlannerSeries,
    cfg: FleetConfig,
    start_s: float,
    window_s: float,
) -> np.ndarray:
    """Ready replicas per tick with no rollout: Planner scaling only."""
    tick = cfg.tick_s
    n = int(round(window_s / tick))
    ticks = start_s + np.arange(n) * tick
    k = np.minimum((ticks // series.interval_s).astype(int), len(series.desired) - 1)
    desired = series.desired[k]
    return _steady(
        Fleet.steady(cfg, "old", int(desired[0]), now=start_s), "old", ticks, desired
    )


def simulate(
    load: np.ndarray,
    series: PlannerSeries,
    cfg: FleetConfig,
    arm: Arm,
    start_s: float,
    window_s: float,
    baseline_ready: Optional[np.ndarray] = None,
) -> Result:
    """Simulate one arm. Pass ``baseline_ready`` from :func:`baseline` to reuse it."""
    tick = cfg.tick_s
    i0 = int(round(start_s / tick))
    n = int(round(window_s / tick))
    if i0 + n > len(load):
        raise ValueError("window runs past the end of the trace")
    ticks = start_s + np.arange(n) * tick
    k = np.minimum((ticks // series.interval_s).astype(int), len(series.desired) - 1)
    desired = series.desired[k]
    held = np.maximum.accumulate(desired)  # no scale-down during the rollout
    window_load = load[i0 : i0 + n]

    def held_fn(t: float) -> int:
        return int(held[min(int(round((t - start_s) / tick)), n - 1)])

    def floor_fn(t: float) -> Optional[int]:
        return int(series.min_serving[series.index(t)])

    fleet = Fleet.steady(cfg, "old", int(desired[0]), now=start_s)
    run = run_rollout(
        fleet,
        start_s,
        start_s + window_s - tick,
        held_fn,
        arm.max_surge,
        arm.max_unavailable,
        floor_fn if arm.paced else None,
        arm.floor_cap,
    )
    m = len(run.samples)
    ready = np.zeros(n, dtype=int)
    ready[:m] = [s.old_ready + s.new_ready for s in run.samples]
    if m < n:
        ready[m:] = _steady(fleet, "new", ticks[m:], desired[m:])

    if baseline_ready is None:
        baseline_ready = baseline(load, series, cfg, start_s, window_s)
    arm_breach = window_load > ready
    base_breach = window_load > baseline_ready

    gpus = np.array([s.gpus for s in run.samples]) if m else np.zeros(0)
    surge = np.maximum(0, gpus - held[:m] * cfg.gpus_per_replica)
    stalled = sum(
        1 for s in run.samples if not s.targets_changed and s.new_starting == 0
    )
    return Result(
        sla_min=float(np.sum(arm_breach) * tick / 60),
        baseline_sla_min=float(np.sum(base_breach) * tick / 60),
        induced_sla_min=float(np.sum(arm_breach & ~base_breach) * tick / 60),
        completion_min=(
            (run.completed_at - start_s) if run.completed_at is not None else window_s
        )
        / 60,
        completed=run.completed_at is not None,
        stall_min=stalled * tick / 60,
        floor_limited_min=sum(1 for s in run.samples if s.floor_limited) * tick / 60,
        surge_gpu_h=float(surge.sum() * tick / 3600),
        peak_gpus=int(gpus.max()) if m else 0,
    )
