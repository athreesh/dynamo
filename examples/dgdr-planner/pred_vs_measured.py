#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluation only: compare a DGDR Candidate's simulated metrics with a measured replay.

Each pair names a Candidate (its JSON, with status.metrics from the DGDR Run) and the per-request
results of a GPU replay of the same deployment shape (replay.py rows: sched_s, error, ttft_ms,
itl_ms, chunks, completion_tokens). The measured side is summarised with phases.py's rule: per-token
ITL = itl_ms * (chunks - 1) / (completion_tokens - 1), and a request meets the SLA when it completed
with TTFT <= ttft and per-token ITL <= itl.

Error is (simulated - measured) / measured. The median of |error| per metric is taken over pairs
marked comparable only: same shape, fixed replica count, and a measured window drawn from the
workload that was simulated. Other pairs are listed with the reason they are excluded.

pairs.json: [{"label", "candidate", "results", "window_s": [from, to] | null, "comparable": bool,
              "note": str, "group": str (optional, for rank agreement)}]
Paths may use $VARS.

python3 pred_vs_measured.py pairs.json --out table   # writes table.json and table.md
"""

import argparse
import gzip
import json
import os
import statistics

METRICS = [
    ("sla_attainment", "SLA met"),
    ("p50_ttft_ms", "p50 TTFT"),
    ("p90_ttft_ms", "p90 TTFT"),
    ("p50_itl_ms", "p50 ITL"),
    ("p90_itl_ms", "p90 ITL"),
]


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, int(len(xs) * p / 100))] if xs else None


def measured(path, window, ttft, itl):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if window:
        rows = [r for r in rows if window[0] <= r["sched_s"] < window[1]]
    ok = 0
    for r in rows:
        n, c = r.get("completion_tokens") or 0, r.get("chunks") or 0
        if r.get("itl_ms") is not None and n > 1 and c > 1:
            r["itl_ms"] = r["itl_ms"] * (c - 1) / (n - 1)
        ok += bool(
            not r["error"]
            and n
            and r["ttft_ms"] is not None
            and r["ttft_ms"] <= ttft
            and (r["itl_ms"] or 0) <= itl
        )
    return {
        "requests": len(rows),
        "errors": sum(bool(r["error"]) for r in rows),
        "sla_attainment": ok / max(len(rows), 1),
        "p50_ttft_ms": pct([r["ttft_ms"] for r in rows], 50),
        "p90_ttft_ms": pct([r["ttft_ms"] for r in rows], 90),
        "p50_itl_ms": pct([r["itl_ms"] for r in rows], 50),
        "p90_itl_ms": pct([r["itl_ms"] for r in rows], 90),
    }


def simulated(path):
    with open(path) as f:
        m = json.load(f)["status"]["metrics"]
    return {
        "requests": m["completed_requests"],
        "gpus": m.get("usedGpus"),
        "sla_attainment": m["goodput_completed_requests"] / m["completed_requests"],
        "p50_ttft_ms": m["median_ttft_ms"],
        "p90_ttft_ms": m["p90_ttft_ms"],
        "p50_itl_ms": m["median_itl_ms"],
        "p90_itl_ms": m["p90_itl_ms"],
    }


def rank(rows, side):
    # Better = higher SLA attainment, then lower p90 TTFT.
    order = sorted(
        rows, key=lambda r: (-r[side]["sla_attainment"], r[side]["p90_ttft_ms"])
    )
    return [r["label"] for r in order]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pairs")
    ap.add_argument("--out", required=True, help="prefix for .json and .md")
    ap.add_argument("--ttft", type=float, default=2000)
    ap.add_argument("--itl", type=float, default=25)
    ap.add_argument("--bar", type=float, default=0.20, help="median |error| bar")
    a = ap.parse_args()
    with open(a.pairs) as f:
        pairs = json.load(f)

    rows = []
    for p in pairs:
        sim = simulated(os.path.expandvars(p["candidate"]))
        meas = measured(
            os.path.expandvars(p["results"]), p.get("window_s"), a.ttft, a.itl
        )
        err = {k: (sim[k] - meas[k]) / meas[k] if meas[k] else None for k, _ in METRICS}
        rows.append({**p, "simulated": sim, "measured": meas, "error": err})

    comp = [r for r in rows if r["comparable"]]
    summary = {}
    for k, _ in METRICS:
        errs = [abs(r["error"][k]) for r in comp if r["error"][k] is not None]
        med = statistics.median(errs) if errs else None
        summary[k] = {
            "pairs": len(errs),
            "median_abs_error": med,
            "within_bar": med is not None and med <= a.bar,
        }
    groups = {}
    for r in comp:
        if r.get("group"):
            groups.setdefault(r["group"], []).append(r)
    ranking = {
        g: {
            "simulated": rank(rs, "simulated"),
            "measured": rank(rs, "measured"),
            "agree": rank(rs, "simulated") == rank(rs, "measured"),
        }
        for g, rs in groups.items()
        if len(rs) > 1
    }
    out = {
        "sla": {"ttft_ms": a.ttft, "itl_ms": a.itl},
        "bar": a.bar,
        "summary": summary,
        "ranking": ranking,
        "pairs": rows,
    }
    with open(a.out + ".json", "w") as f:
        json.dump(out, f, indent=1)

    def fmt(k, v):
        if v is None:
            return "-"
        return f"{100 * v:.1f}%" if k == "sla_attainment" else f"{v:.1f}"

    md = [
        "| Pair | Comparable | Requests sim/meas | "
        + " | ".join(f"{n} sim / meas (err)" for _, n in METRICS)
        + " |",
        "|---" * (3 + len(METRICS)) + "|",
    ]
    for r in rows:
        s, m, e = r["simulated"], r["measured"], r["error"]
        cells = [
            f"{fmt(k, s[k])} / {fmt(k, m[k])} ("
            + ("-" if e[k] is None else f"{100 * e[k]:+.0f}%")
            + ")"
            for k, _ in METRICS
        ]
        md.append(
            f"| {r['label']} | {'yes' if r['comparable'] else 'no: ' + r['note']} | "
            f"{s['requests']}/{m['requests']} | " + " | ".join(cells) + " |"
        )
    md.append("")
    md.append(f"Median |error| over comparable pairs (bar {100 * a.bar:.0f}%):")
    for k, n in METRICS:
        v = summary[k]
        md.append(
            f"- {n}: "
            + (
                "no pairs"
                if v["median_abs_error"] is None
                else f"{100 * v['median_abs_error']:.1f}% over {v['pairs']} pairs"
                + (" (within)" if v["within_bar"] else " (outside)")
            )
        )
    for g, v in ranking.items():
        md.append(
            f"- Ranking {g}: simulated {v['simulated']}, measured {v['measured']}, "
            + ("agree" if v["agree"] else "DISAGREE")
        )
    with open(a.out + ".md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
