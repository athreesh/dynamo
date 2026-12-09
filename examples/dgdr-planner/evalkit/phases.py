"""Per-phase SLA attainment for a step-load replay: 1x (scheduled < 300 s) and 3x (>= 300 s), plus
per-minute TTFT p50/p90 and attainment. A request meets the SLA when it completed with TTFT <= ttft
and per-token ITL <= itl (summarize.py's rule).

python3 phases.py RESULTS.jsonl --ttft 2000 --itl 25 [--expect N] > phases.json"""
import argparse, json

ap = argparse.ArgumentParser()
ap.add_argument("results")
ap.add_argument("--ttft", type=float, default=2000)
ap.add_argument("--itl", type=float, default=25)
ap.add_argument(
    "--expect", type=int, help="scheduled requests; require one result per id 0..N-1"
)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.results)]
if a.expect is not None:
    ids = [r.get("id") for r in rows]
    if len(ids) != a.expect or set(ids) != set(range(a.expect)):
        missing = len(set(range(a.expect)) - set(ids))
        raise SystemExit(
            f"incomplete replay: {len(ids)} results, {len(set(ids))} unique ids, "
            f"{missing} of {a.expect} scheduled requests missing"
        )
for r in rows:
    if (
        r.get("itl_ms") is not None
        and r.get("completion_tokens")
        and r["completion_tokens"] > 1
        and r["chunks"] > 1
    ):
        r["itl_ms"] = r["itl_ms"] * (r["chunks"] - 1) / (r["completion_tokens"] - 1)
    r["ok"] = bool(
        not r["error"]
        and r["completion_tokens"]
        and r["ttft_ms"] is not None
        and r["ttft_ms"] <= a.ttft
        and (r["itl_ms"] or 0) <= a.itl
    )


def pct(xs, p):
    xs = sorted(x for x in xs if x is not None)
    return round(xs[min(len(xs) - 1, int(len(xs) * p / 100))], 1) if xs else None


def stats(rs):
    return {
        "requests": len(rs),
        "sla_attainment": round(sum(r["ok"] for r in rs) / max(len(rs), 1), 4),
        "errors": sum(bool(r["error"]) for r in rs),
        "p50_ttft_ms": pct([r["ttft_ms"] for r in rs], 50),
        "p90_ttft_ms": pct([r["ttft_ms"] for r in rs], 90),
        "p50_itl_ms": pct([r["itl_ms"] for r in rs], 50),
        "p90_itl_ms": pct([r["itl_ms"] for r in rs], 90),
    }


out = {
    "sla": {"ttft_ms": a.ttft, "itl_ms": a.itl},
    "all": stats(rows),
    "phase_1x": stats([r for r in rows if r["sched_s"] < 300]),
    "phase_3x": stats([r for r in rows if r["sched_s"] >= 300]),
    "per_minute": [],
}
for m in range(0, 30):
    rs = [r for r in rows if m * 60 <= r["sched_s"] < (m + 1) * 60]
    if rs:
        s = stats(rs)
        out["per_minute"].append(
            {
                "minute": m,
                **{
                    k: s[k]
                    for k in (
                        "requests",
                        "sla_attainment",
                        "p50_ttft_ms",
                        "p90_ttft_ms",
                        "p50_itl_ms",
                    )
                },
            }
        )
print(json.dumps(out, indent=1))
