# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The P1 sweep (decisions D006-D009): every shape x arm x start x seed.

Resumable: each task writes one CSV under ``<out>/runs/``, and a task whose
file exists is skipped. Planner forecasts are cached per (trace, N, seed)
under ``<out>/series/`` because they do not depend on the arm, startup time,
GPU headroom or utilization.
"""

from __future__ import annotations

import csv
import functools
import itertools
import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .engine import Arm, baseline, simulate
from .fleet import FleetConfig
from .planner_driver import PlannerSeries, planner_series
from .traces import DAY_S, TraceSpec, make_trace

TICK_S = 10.0
WINDOW_S = 12 * 3600.0
INTERVAL_S = 180.0

UNAVAILABLE = ["0", "1", "10%", "25%", "50%", "75%", "100%"]
SURGE = ["0", "1", "10%", "25%", "50%", "100%"]
C_BASE_UNAVAILABLE = ["25%", "50%", "100%"]
FLOOR_CAPS = ["desired", "spec"]


def static_arms() -> list[Arm]:
    return [
        Arm(f"S u={u} s={s}", s, u) for u, s in itertools.product(UNAVAILABLE, SURGE)
    ]


def paced_arms() -> list[Arm]:
    return [
        Arm(f"C u={u} s={s} cap={c}", s, u, paced=True, floor_cap=c)
        for c, u, s in itertools.product(FLOOR_CAPS, C_BASE_UNAVAILABLE, SURGE)
    ]


ARM_A = "S u=25% s=25%"
ARM_C_DEFAULT = "C u=25% s=25% cap=desired"


@dataclass(frozen=True)
class Grid:
    traces: tuple[TraceSpec, ...]
    replicas: tuple[int, ...]
    startup_min: tuple[float, ...]
    headroom: tuple[str, ...]  # "0", "1", "25%", "inf"
    utilization: tuple[float, ...]
    seeds: tuple[int, ...]
    start_hours: tuple[int, ...]
    # Utilization values other than the first run only on these replica counts.
    sensitivity_replicas: tuple[int, ...] = ()


FULL = Grid(
    traces=(
        TraceSpec("diurnal", 1.5),
        TraceSpec("diurnal", 3),
        TraceSpec("diurnal", 6),
        TraceSpec("bursty", 3, 1),
        TraceSpec("bursty", 3, 4),
    ),
    replicas=(4, 8, 16, 32, 64),
    startup_min=(2, 5, 10, 20),
    headroom=("0", "1", "25%", "inf"),
    utilization=(0.8, 1.0),
    seeds=(0, 1, 2),
    start_hours=(0, 3, 6, 9, 12, 15, 18, 21),
    sensitivity_replicas=(8, 32),
)

QUICK = Grid(
    traces=(TraceSpec("diurnal", 3),),
    replicas=(8,),
    startup_min=(5,),
    headroom=("1",),
    utilization=(0.8,),
    seeds=(0,),
    start_hours=(6, 15),
)


@dataclass(frozen=True)
class Task:
    trace: TraceSpec
    replicas: int
    seed: int
    startup_min: float
    headroom: str
    utilization: float

    @property
    def key(self) -> str:
        return (
            f"{self.trace.name}_n{self.replicas}_s{self.seed}_st{self.startup_min:g}"
            f"_h{self.headroom.replace('%', 'pct')}_u{self.utilization:g}"
        )


def tasks(grid: Grid) -> list[Task]:
    out = []
    for trace, n, seed, st, h, u in itertools.product(
        grid.traces,
        grid.replicas,
        grid.seeds,
        grid.startup_min,
        grid.headroom,
        grid.utilization,
    ):
        if (
            u != grid.utilization[0]
            and grid.sensitivity_replicas
            and n not in grid.sensitivity_replicas
        ):
            continue
        out.append(Task(trace, n, seed, st, h, u))
    return out


def gpu_cap(peak_desired: int, headroom: str) -> int | None:
    if headroom == "inf":
        return None
    if headroom.endswith("%"):
        return peak_desired + math.ceil(peak_desired * int(headroom[:-1]) / 100)
    return peak_desired + int(headroom)


def _series(
    out: Path, trace: TraceSpec, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load and the warmed ARIMA forecast/observations, cached on disk."""
    path = out / "series" / f"{trace.name}_n{n}_s{seed}.npz"
    load = make_trace(trace, n, seed, TICK_S)
    if path.exists():
        z = np.load(path)
        return load, z["forecast"], z["observed"]
    s = planner_series(load, TICK_S, interval_s=INTERVAL_S)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, forecast=s.forecast, observed=s.observed)
    os.replace(tmp, path)
    return load, s.forecast, s.observed


def series_for(
    forecast: np.ndarray, observed: np.ndarray, utilization: float
) -> PlannerSeries:
    desired = np.maximum(1, np.ceil(forecast / utilization)).astype(int)
    min_serving = np.ceil(np.maximum(forecast, observed) / 0.9).astype(int)
    return PlannerSeries(INTERVAL_S, observed, forecast, desired, min_serving)


FIELDS = [
    "trace", "replicas", "seed", "startup_min", "headroom", "utilization", "start_h", "arm",
    "sla_min", "baseline_sla_min", "induced_sla_min", "completion_min", "completed",
    "stall_min", "floor_limited_min", "surge_gpu_h", "peak_gpus", "gpu_cap",
]  # fmt: skip


def run_task(
    task: Task, out: Path, start_hours: tuple[int, ...], arms: list[Arm]
) -> str:
    dest = out / "runs" / f"{task.key}.csv"
    if dest.exists():
        return "skip"
    logging.disable(logging.WARNING)
    load, forecast, observed = _series(out, task.trace, task.replicas, task.seed)
    series = series_for(forecast, observed, task.utilization)
    cap = gpu_cap(int(series.desired.max()), task.headroom)
    cfg = FleetConfig(
        startup_s=task.startup_min * 60, gpu_cap=cap, terminate_s=30.0, tick_s=TICK_S
    )
    rows = []
    for h in start_hours:
        start = DAY_S + h * 3600.0
        base_ready = baseline(load, series, cfg, start, WINDOW_S)
        for arm in arms:
            r = simulate(load, series, cfg, arm, start, WINDOW_S, base_ready)
            rows.append(
                dict(
                    trace=task.trace.name, replicas=task.replicas, seed=task.seed,
                    startup_min=task.startup_min, headroom=task.headroom,
                    utilization=task.utilization, start_h=h, arm=arm.name,
                    sla_min=r.sla_min, baseline_sla_min=r.baseline_sla_min,
                    induced_sla_min=r.induced_sla_min, completion_min=r.completion_min,
                    completed=int(r.completed), stall_min=r.stall_min,
                    floor_limited_min=r.floor_limited_min, surge_gpu_h=r.surge_gpu_h,
                    peak_gpus=r.peak_gpus, gpu_cap=cap if cap is not None else -1,
                )
            )  # fmt: skip
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, dest)
    return "done"


def _prepare_series(out: Path, trace: TraceSpec, n: int, seed: int) -> str:
    logging.disable(logging.WARNING)
    _series(out, trace, n, seed)
    return f"{trace.name}_n{n}_s{seed}"


def single_threaded_blas() -> None:
    """Pool initializer: one BLAS thread per worker process.

    Without it every worker's BLAS spawns a thread per core; 16 workers on a
    32-core host reached a load average of 75 before any series finished.
    threadpoolctl comes with scikit-learn, a pmdarima dependency.
    """
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    threadpool_limits(1)


def run(
    grid: Grid, out: Path, workers: int, log=functools.partial(print, flush=True)
) -> int:
    """Run every task in ``grid``; return the number of tasks run now."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "grid.txt").write_text(repr(grid) + "\n")
    arms = static_arms() + paced_arms()
    todo = [t for t in tasks(grid) if not (out / "runs" / f"{t.key}.csv").exists()]
    keys = sorted(
        {(t.trace, t.replicas, t.seed) for t in todo},
        key=lambda k: (k[0].name, k[1], k[2]),
    )
    log(f"{len(todo)} tasks to run, {len(keys)} forecast series, {workers} workers")
    with ProcessPoolExecutor(
        max_workers=workers, initializer=single_threaded_blas
    ) as pool:
        for i, f in enumerate(
            as_completed([pool.submit(_prepare_series, out, *k) for k in keys]), 1
        ):
            log(f"series {i}/{len(keys)} {f.result()}")
        futures = {
            pool.submit(run_task, t, out, grid.start_hours, arms): t for t in todo
        }
        for i, f in enumerate(as_completed(futures), 1):
            f.result()
            if i % 10 == 0 or i == len(futures):
                log(f"tasks {i}/{len(futures)}")
    return len(todo)
