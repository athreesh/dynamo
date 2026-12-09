# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Aggregate sweep runs into per-shape arm comparisons, verdicts and charts.

Rules are fixed in decisions D006, D007, D009 and D010:

* Per shape, each arm's metrics are means over its rollouts (start x seed).
* B (best static) and C* (best paced base) are chosen lexicographically on
  (SLA metric, completion, surge GPU-h) in hindsight.
* "C beats B": SLA_C <= SLA_B exactly and completion better by
  >= max(1%, 1 min) or GPU-h better by >= max(1%, 0.01 h); or
  SLA_C < SLA_B - max(1%, 0.1 min).
* Two SLA metrics, each with its own verdict: raw ``sla_min`` and
  tick-aligned ``induced_sla_min``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .sweep import ARM_A, ARM_C_DEFAULT

SHAPE = ["trace", "replicas", "startup_min", "headroom", "utilization"]
METRICS = {"raw": "sla_min", "induced": "induced_sla_min"}
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = (
    "#257de0",
    "#f47230",
    "#00b894",
    "#d9d9d9",
    "#191919",
    "#666666",
)


def load_runs(out: Path) -> pd.DataFrame:
    files = sorted((out / "runs").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no runs under {out / 'runs'}")
    return pd.concat(
        [pd.read_csv(f, dtype={"headroom": str}) for f in files], ignore_index=True
    )


def aggregate(runs: pd.DataFrame) -> pd.DataFrame:
    agg = runs.groupby(SHAPE + ["arm"], as_index=False).agg(
        sla_min=("sla_min", "mean"),
        induced_sla_min=("induced_sla_min", "mean"),
        baseline_sla_min=("baseline_sla_min", "mean"),
        completion_min=("completion_min", "mean"),
        completed_frac=("completed", "mean"),
        stall_min=("stall_min", "mean"),
        floor_limited_min=("floor_limited_min", "mean"),
        surge_gpu_h=("surge_gpu_h", "mean"),
        rollouts=("completed", "size"),
    )
    agg["kind"] = agg["arm"].str[0]
    agg["cap"] = agg["arm"].str.extract(r"cap=(\w+)", expand=False).fillna("")
    return agg


def best(group: pd.DataFrame, sla: str) -> pd.Series:
    return group.sort_values([sla, "completion_min", "surge_gpu_h", "arm"]).iloc[0]


def better(a: float, b: float, rel: float, floor: float) -> bool:
    """``a`` is lower than ``b`` by at least max(rel * b, floor)."""
    return a <= b - max(rel * abs(b), floor)


def c_beats_b(c: pd.Series, b: pd.Series, sla: str) -> str:
    """Return the winning criterion, or "" when C does not beat B."""
    if better(c[sla], b[sla], 0.01, 0.1):
        return "sla"
    if c[sla] <= b[sla]:
        if better(c["completion_min"], b["completion_min"], 0.01, 1.0):
            return "time"
        if better(c["surge_gpu_h"], b["surge_gpu_h"], 0.01, 0.01):
            return "gpu"
    return ""


def dominated_by_static(c: pd.Series, statics: pd.DataFrame, sla: str) -> bool:
    cols = [sla, "completion_min", "surge_gpu_h"]
    no_worse = (statics[cols] <= c[cols].values).all(axis=1)
    strictly = (statics[cols] < c[cols].values).any(axis=1)
    return bool((no_worse & strictly).any())


def verdicts(agg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for shape, g in agg.groupby(SHAPE):
        statics = g[g.kind == "S"]
        for metric, sla in METRICS.items():
            b = best(statics, sla)
            a = g[g.arm == ARM_A].iloc[0]
            for label, c in (
                ("C*", best(g[(g.kind == "C") & (g.cap == "desired")], sla)),
                ("C*spec", best(g[(g.kind == "C") & (g.cap == "spec")], sla)),
                ("C-default", g[g.arm == ARM_C_DEFAULT].iloc[0]),
            ):
                rows.append(
                    dict(
                        zip(SHAPE, shape),
                        metric=metric, c_label=label, c_arm=c.arm, b_arm=b.arm,
                        a_sla=a[sla], b_sla=b[sla], c_sla=c[sla],
                        a_completion=a.completion_min, b_completion=b.completion_min,
                        c_completion=c.completion_min,
                        a_gpu_h=a.surge_gpu_h, b_gpu_h=b.surge_gpu_h, c_gpu_h=c.surge_gpu_h,
                        b_completed=b.completed_frac, c_completed=c.completed_frac,
                        c_beats_b=c_beats_b(c, b, sla),
                        c_dominated=dominated_by_static(c, statics, sla),
                        completion_gain_pct=100 * (b.completion_min - c.completion_min) / b.completion_min,
                        gpu_gain_pct=100 * (b.surge_gpu_h - c.surge_gpu_h) / b.surge_gpu_h
                        if b.surge_gpu_h > 0 else 0.0,
                    )
                )  # fmt: skip
    return pd.DataFrame(rows)


def summary(v: pd.DataFrame) -> pd.DataFrame:
    v = v.assign(win=v.c_beats_b != "")
    return (
        v.groupby(["metric", "c_label"])
        .agg(
            shapes=("win", "size"),
            c_wins=("win", "sum"),
            wins_time=("c_beats_b", lambda s: int((s == "time").sum())),
            wins_gpu=("c_beats_b", lambda s: int((s == "gpu").sum())),
            wins_sla=("c_beats_b", lambda s: int((s == "sla").sum())),
            c_dominated=("c_dominated", "sum"),
        )
        .reset_index()
    )


def win_map(v: pd.DataFrame, metric: str, c_label: str, path: Path) -> None:
    """Small multiples: rows = trace, cols = startup; cells = replicas x headroom."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    d = v[
        (v.metric == metric)
        & (v.c_label == c_label)
        & (v.utilization == v.utilization.min())
    ]
    traces, startups = sorted(d.trace.unique()), sorted(d.startup_min.unique())
    reps = sorted(d.replicas.unique())
    heads = sorted(d.headroom.unique(), key=lambda h: (h == "inf", h.endswith("%"), h))
    fig, axes = plt.subplots(
        len(traces), len(startups), figsize=(2.6 * len(startups) + 1, 2.2 * len(traces) + 1),
        squeeze=False, sharex=True, sharey=True,
    )  # fmt: skip
    for i, tr in enumerate(traces):
        for j, st in enumerate(startups):
            ax = axes[i][j]
            cell = d[(d.trace == tr) & (d.startup_min == st)]
            for _, r in cell.iterrows():
                x, y = reps.index(r.replicas), heads.index(r.headroom)
                color = BLUE if r.c_beats_b else GRAY
                ax.add_patch(
                    plt.Rectangle((x - 0.46, y - 0.46), 0.92, 0.92, color=color, lw=0)
                )
                if r.c_beats_b == "time":
                    txt = f"-{r.completion_gain_pct:.0f}%t"
                elif r.c_beats_b == "gpu":
                    txt = f"-{r.gpu_gain_pct:.0f}%g"
                elif r.c_beats_b == "sla":
                    txt = f"-{r.b_sla - r.c_sla:.0f}m"
                else:
                    txt = ""
                ax.text(
                    x,
                    y,
                    txt,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if txt else INK,
                )
            ax.set_xlim(-0.5, len(reps) - 0.5)
            ax.set_ylim(-0.5, len(heads) - 0.5)
            ax.set_xticks(
                range(len(reps)), [str(r) for r in reps], fontsize=7, color=INK2
            )
            ax.set_yticks(range(len(heads)), heads, fontsize=7, color=INK2)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0)
            if i == 0:
                ax.set_title(f"startup {st:g} min", fontsize=9, color=INK)
            if j == 0:
                ax.set_ylabel(f"{tr}\nGPU headroom", fontsize=8, color=INK)
            if i == len(traces) - 1:
                ax.set_xlabel("peak replicas", fontsize=8, color=INK)
    fig.legend(
        handles=[Patch(color=BLUE, label=f"{c_label} beats B (label: gain; t=time, g=GPU-h, m=SLA min)"),
                 Patch(color=GRAY, label="no win for C")],
        loc="upper center", ncol=2, frameon=False, fontsize=8,
    )  # fmt: skip
    fig.suptitle(
        f"Where {c_label} beats the best static setting B ({metric} SLA)",
        y=1.0,
        fontsize=11,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write(out: Path) -> dict[str, Path]:
    """Write tables and charts under ``<out>/report``; return their paths."""
    dest = out / "report"
    dest.mkdir(parents=True, exist_ok=True)
    agg = aggregate(load_runs(out))
    v = verdicts(agg)
    paths = {
        "arms": dest / "arms_by_shape.csv",
        "verdicts": dest / "verdicts.csv",
        "summary": dest / "summary.csv",
    }
    agg.to_csv(paths["arms"], index=False)
    v.to_csv(paths["verdicts"], index=False)
    summary(v).to_csv(paths["summary"], index=False)
    for metric in METRICS:
        for label in ("C*", "C-default"):
            p = dest / f"winmap_{metric}_{label.replace('*', 'star')}.png"
            win_map(v, metric, label, p)
            paths[p.stem] = p
    return paths
