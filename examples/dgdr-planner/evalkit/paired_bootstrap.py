"""Paired 30-s-block bootstrap of in-SLA share, arm A minus arm B, on the same trace (same request ids).
SLA rule as phases.py. Usage: paired_bootstrap.py A.jsonl B.jsonl [--from S] [--n 10000]"""
import json, random, sys, argparse

ap = argparse.ArgumentParser()
ap.add_argument("a")
ap.add_argument("b")
ap.add_argument("--from", dest="t0", type=float, default=300)
ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--block", type=float, default=30)
x = ap.parse_args()


def load(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        itl = r.get("itl_ms")
        if (
            itl is not None
            and (r.get("completion_tokens") or 0) > 1
            and r["chunks"] > 1
        ):
            itl = itl * (r["chunks"] - 1) / (r["completion_tokens"] - 1)
        out[r["id"]] = (
            r["sched_s"],
            bool(
                not r["error"]
                and r["completion_tokens"]
                and r["ttft_ms"] is not None
                and r["ttft_ms"] <= 2000
                and (itl or 0) <= 25
            ),
        )
    return out


A, B = load(x.a), load(x.b)
ids = sorted(set(A) & set(B))
assert len(ids) == len(A) == len(B), "traces differ"
blocks = {}
for i in ids:
    s = A[i][0]
    if s < x.t0:
        continue
    k = int((s - x.t0) // x.block)
    blocks.setdefault(k, [0, 0, 0])
    b = blocks[k]
    b[0] += 1
    b[1] += A[i][1]
    b[2] += B[i][1]
bl = list(blocks.values())
n = sum(b[0] for b in bl)
d = (sum(b[1] for b in bl) - sum(b[2] for b in bl)) / n
rng = random.Random(0)
ds = []
for _ in range(x.n):
    s = [bl[rng.randrange(len(bl))] for _ in bl]
    m = sum(b[0] for b in s)
    ds.append((sum(b[1] for b in s) - sum(b[2] for b in s)) / m)
ds.sort()
print(
    json.dumps(
        {
            "a": x.a.split("/")[-2],
            "b": x.b.split("/")[-2],
            "requests": n,
            "blocks": len(bl),
            "a_pct": round(100 * sum(b[1] for b in bl) / n, 2),
            "b_pct": round(100 * sum(b[2] for b in bl) / n, 2),
            "diff_pts": round(100 * d, 2),
            "ci95_pts": [
                round(100 * ds[int(0.025 * x.n)], 2),
                round(100 * ds[int(0.975 * x.n)], 2),
            ],
            "p_a_le_b": round(sum(v <= 0 for v in ds) / x.n, 4),
        }
    )
)
