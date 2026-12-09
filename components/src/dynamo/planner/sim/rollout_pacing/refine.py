# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dense static refinement of shapes where C beat B in discovery (decision D012).

The discovery grid has gaps (maxUnavailable jumps from 10% to 25%, and its
integers stop at 1), so a static budget equivalent to C's floor may be
missing. For every shape where C* or C-default beats B, this reruns static
arms on the same 24 trials over a dense grid, re-chooses B over the union of
both grids, and recomputes the verdict. Gate A counts only surviving wins.
"""

from __future__ import annotations

import csv
import functools
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .engine import Arm, baseline, simulate
from .fleet import FleetConfig
from .report import (
    METRICS,
    SHAPE,
    aggregate,
    best,
    c_beats_b,
    dominated_by_static,
    load_runs,
    verdicts,
)
from .sweep import (
    FIELDS,
    FULL,
    TICK_S,
    WINDOW_S,
    Task,
    _series,
    gpu_cap,
    series_for,
    single_threaded_blas,
)
from .traces import DAY_S

SURGE_FINE = [str(i) for i in range(9)] + ["10%", "25%", "50%", "100%"]


def fine_static_arms(peak_desired: int) -> list[Arm]:
    """Every integer maxUnavailable up to peak desired, plus 0-100% in 5% steps."""
    unavailable = [str(i) for i in range(peak_desired + 1)] + [
        f"{p}%" for p in range(5, 101, 5)
    ]
    surge = SURGE_FINE + ([str(peak_desired)] if peak_desired > 8 else [])
    return [Arm(f"F u={u} s={s}", s, u) for u in unavailable for s in surge]


def winning_shapes(
    v: pd.DataFrame, criteria: tuple[str, ...] = ("time", "gpu", "sla")
) -> pd.DataFrame:
    """Shapes where C* or C-default beat B on one of ``criteria`` (decision D014)."""
    wins = v[v.c_beats_b.isin(criteria) & v.c_label.isin(["C*", "C-default"])]
    return wins[SHAPE].drop_duplicates().reset_index(drop=True)


def _run(task: Task, out: Path, start_hours: tuple[int, ...]) -> str:
    dest = out / "runs_refine" / f"{task.key}.csv"
    if dest.exists():
        return "skip"
    logging.disable(logging.WARNING)
    load, forecast, observed = _series(out, task.trace, task.replicas, task.seed)
    series = series_for(forecast, observed, task.utilization)
    peak = int(series.desired.max())
    cap = gpu_cap(peak, task.headroom)
    cfg = FleetConfig(
        startup_s=task.startup_min * 60, gpu_cap=cap, terminate_s=30.0, tick_s=TICK_S
    )
    rows = []
    for h in start_hours:
        start = DAY_S + h * 3600.0
        base_ready = baseline(load, series, cfg, start, WINDOW_S)
        for arm in fine_static_arms(peak):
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


def refine_tasks(shapes: pd.DataFrame, seeds=FULL.seeds) -> list[Task]:
    by_name = {t.name: t for t in FULL.traces}
    return [
        Task(
            by_name[s.trace],
            int(s.replicas),
            seed,
            float(s.startup_min),
            str(s.headroom),
            float(s.utilization),
        )
        for s in shapes.itertuples()
        for seed in seeds
    ]


def run(
    out: Path,
    workers: int,
    criteria: tuple[str, ...] = ("time", "sla"),
    log=functools.partial(print, flush=True),
) -> int:
    shapes = winning_shapes(verdicts(aggregate(load_runs(out))), criteria)
    todo = [
        t
        for t in refine_tasks(shapes)
        if not (out / "runs_refine" / f"{t.key}.csv").exists()
    ]
    log(
        f"{len(shapes)} winning shapes, {len(todo)} refinement tasks, {workers} workers"
    )
    with ProcessPoolExecutor(
        max_workers=workers, initializer=single_threaded_blas
    ) as pool:
        futures = [pool.submit(_run, t, out, FULL.start_hours) for t in todo]
        for i, f in enumerate(as_completed(futures), 1):
            f.result()
            if i % 10 == 0 or i == len(futures):
                log(f"refine {i}/{len(futures)}")
    return len(todo)


def refined_verdicts(
    out: Path, criteria: tuple[str, ...] = ("time", "sla")
) -> pd.DataFrame:
    """Discovery verdicts for refined shapes, with B re-chosen over both grids.

    A row survives only if both its discovery and refined verdicts are wins on
    one of ``criteria`` (S006, S007): GPU-only rows on a shape refined for a
    time win do not count unless ``gpu`` is in ``criteria``.
    """
    agg = aggregate(load_runs(out))
    files = sorted((out / "runs_refine").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no refinement runs under {out / 'runs_refine'}")
    fine = aggregate(
        pd.concat(
            [pd.read_csv(f, dtype={"headroom": str}) for f in files], ignore_index=True
        )
    )
    fine = fine[fine.rollouts == len(FULL.seeds) * len(FULL.start_hours)]
    v = verdicts(agg)
    rows = []
    for shape, g in fine.groupby(SHAPE):
        disc = agg.set_index(SHAPE).loc[shape].reset_index()
        statics = pd.concat([disc[disc.kind == "S"], g], ignore_index=True)
        vs = v.set_index(SHAPE).loc[shape].reset_index()
        for _, row in vs[vs.c_label.isin(["C*", "C-default"])].iterrows():
            sla = METRICS[row.metric]
            b = best(statics, sla)
            c = disc[disc.arm == row.c_arm].iloc[0]
            rows.append(
                dict(
                    zip(SHAPE, shape), metric=row.metric, c_label=row.c_label, c_arm=row.c_arm,
                    discovery_b_arm=row.b_arm, discovery_verdict=row.c_beats_b,
                    refined_b_arm=b.arm, b_sla=b[sla], c_sla=c[sla],
                    b_completion=b.completion_min, c_completion=c.completion_min,
                    b_gpu_h=b.surge_gpu_h, c_gpu_h=c.surge_gpu_h,
                    refined_verdict=c_beats_b(c, b, sla),
                    # S006: a win survives only if it was a win in discovery too.
                    survives=row.c_beats_b in criteria and c_beats_b(c, b, sla) in criteria,
                    dominated_by_union=dominated_by_static(c, statics, sla),
                    completion_gain_pct=100 * (b.completion_min - c.completion_min) / b.completion_min,
                    gpu_gain_pct=100 * (b.surge_gpu_h - c.surge_gpu_h) / b.surge_gpu_h if b.surge_gpu_h > 0 else 0.0,
                )
            )  # fmt: skip
    return pd.DataFrame(rows)
