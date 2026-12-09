"""Evaluation traces built from a user's trace (evaluation tooling, not part of the user workflow).

Reads a Dynamo request_end trace or a Mooncake trace (JSONL, gzip ok) and writes the same rows as
Mooncake JSONL (for replay.py) and as a Dynamo trace (.jsonl.gz, for a DGDR Request), plus stats:

    step      the trace at 1x for --base-seconds, then at --factor x for --step-seconds
    cycle     a compressed daily cycle over --seconds: load 0.5x -> 3x -> 0.5x (half sine)
    mismatch  the trace's arrivals with inputs --input-scale x longer (capped at --max-input)
              and outputs capped at --max-output: a workload the recipe was not built for
    window    the trace's first --seconds unchanged: the replayed window, so a DGDR Request
              can simulate exactly what a replay measures

Load changes are a time warp of the trace's own arrivals: at load multiplier m(t) the trace plays
m(t) times faster. The trace repeats to fill the duration; each repetition gets its own hash-id
space, so repeats do not create prefix-cache hits the user's traffic does not have.

    python3 eval_traces.py step my-workload.jsonl.gz S [--base-seconds 300 --step-seconds 600 --factor 3]
    python3 eval_traces.py cycle my-workload.jsonl.gz D [--seconds 1800 --low 0.5 --high 3]
    python3 eval_traces.py mismatch my-workload.jsonl.gz M [--input-scale 10 --max-input 120000 --max-output 64
        --rate-scale 1]
    python3 eval_traces.py window my-workload.jsonl.gz W300 [--seconds 300]

Writes S.jsonl (Mooncake), S.jsonl.gz (Dynamo) and S.stats.json.
"""

import argparse
import collections
import gzip
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mooncake_to_dynamo import convert  # noqa: E402

BLOCK = 64
HASH_STRIDE = 10**9  # per repetition, larger than any hash id in a trace


def read_rows(path):
    """Mooncake rows (timestamp ms from 0, input/output length, hash_ids), sorted."""
    opener = gzip.open if path.endswith(".gz") else open
    rows = []
    with opener(path, "rt") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if "request" in r:  # Dynamo request_end
                req = r["request"]
                rows.append(
                    {
                        "timestamp": req["request_received_ms"],
                        "input_length": req["replay"]["input_length"],
                        "output_length": req["output_tokens"],
                        "hash_ids": req["replay"]["input_sequence_hashes"],
                    }
                )
            else:
                rows.append(
                    {k: r[k] for k in ("timestamp", "input_length", "output_length")}
                    | {"hash_ids": r.get("hash_ids", [])}
                )
    rows.sort(key=lambda r: r["timestamp"])
    t0 = rows[0]["timestamp"]
    for r in rows:
        r["timestamp"] -= t0
    return rows


def warp(rows, multiplier, seconds):
    """Replay rows (repeated) at load multiplier m(t) for `seconds`; new rows."""
    gaps = [b["timestamp"] - a["timestamp"] for a, b in zip(rows, rows[1:])]
    span = rows[-1]["timestamp"] + (sum(gaps) / len(gaps) if gaps else 1000)
    out, step_ms = [], 100.0
    # Integrate m(t) in 100 ms steps (m held constant within a step) and place each
    # arrival at its exact crossing inside the step, so close arrivals stay apart.
    seg_real, seg_base, loop = 0.0, 0.0, 0
    rate = multiplier(0.0)
    horizon = seconds * 1000.0
    t_real = 0.0
    while t_real < horizon:
        offset = loop * span
        for r in rows:
            target = offset + r["timestamp"]
            while seg_base + rate * step_ms < target and seg_real < horizon:
                seg_base += rate * step_ms
                seg_real += step_ms
                rate = multiplier(seg_real / 1000.0)
            t_real = seg_real + (target - seg_base) / rate
            if t_real >= horizon:
                break
            out.append(
                {
                    "timestamp": int(t_real),
                    "input_length": r["input_length"],
                    "output_length": r["output_length"],
                    "hash_ids": [h + loop * HASH_STRIDE for h in r["hash_ids"]],
                }
            )
        loop += 1
    return out


def mismatch(rows, scale, max_input, max_output, rate_scale):
    out, fresh = [], 5 * HASH_STRIDE
    for r in rows:
        n = min(int(r["input_length"] * scale), max_input)
        blocks = math.ceil(n / BLOCK)
        hashes = list(r["hash_ids"][:blocks])
        while len(hashes) < blocks:  # the added context is unique to each request
            hashes.append(fresh)
            fresh += 1
        out.append(
            {
                "timestamp": int(r["timestamp"] / rate_scale),
                "input_length": n,
                "output_length": max(1, min(r["output_length"], max_output)),
                "hash_ids": hashes,
            }
        )
    return out


def pct(values, q):
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


def stats(rows, phases):
    def one(sel):
        if not sel:
            return {"requests": 0}
        dur = (sel[-1]["timestamp"] - sel[0]["timestamp"]) / 1000 or 1
        isl = [r["input_length"] for r in sel]
        osl = [r["output_length"] for r in sel]
        same = collections.Counter(r["timestamp"] for r in sel).values()
        return {
            "requests": len(sel),
            "rate_rps": round(len(sel) / dur, 3),
            "isl_p50": pct(isl, 0.5),
            "isl_p90": pct(isl, 0.9),
            "isl_max": max(isl),
            "osl_p50": pct(osl, 0.5),
            "osl_p90": pct(osl, 0.9),
            "shared_timestamp_requests": sum(n for n in same if n > 1),
            "max_same_timestamp": max(same),
        }

    result = {"all": one(rows)}
    for name, (lo, hi) in phases.items():
        result[name] = one([r for r in rows if lo <= r["timestamp"] < hi])
    return result


def write(rows, prefix, phases, args):
    with open(prefix + ".jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    convert(prefix + ".jsonl", prefix + ".jsonl.gz", BLOCK, 1796200000000)
    st = stats(rows, phases)
    st["built_with"] = {k: v for k, v in vars(args).items() if k != "func"}
    with open(prefix + ".stats.json", "w") as f:
        json.dump(st, f, indent=1)
    print(json.dumps(st))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("step", "cycle", "mismatch", "window"):
        s = sub.add_parser(name)
        s.add_argument("trace")
        s.add_argument("prefix")
    s = sub.choices["step"]
    s.add_argument("--base-seconds", type=float, default=300)
    s.add_argument("--step-seconds", type=float, default=600)
    s.add_argument("--factor", type=float, default=3)
    s = sub.choices["cycle"]
    s.add_argument("--seconds", type=float, default=1800)
    s.add_argument("--low", type=float, default=0.5)
    s.add_argument("--high", type=float, default=3)
    s = sub.choices["window"]
    s.add_argument(
        "--seconds", type=float, default=300, help="keep arrivals before this time"
    )
    s = sub.choices["mismatch"]
    s.add_argument("--input-scale", type=float, default=10)
    s.add_argument("--max-input", type=int, default=120000)
    s.add_argument("--max-output", type=int, default=64)
    s.add_argument(
        "--rate-scale", type=float, default=1.0, help="arrival rate multiplier"
    )
    args = p.parse_args()

    rows = read_rows(args.trace)
    if args.mode == "step":
        base, total = args.base_seconds, args.base_seconds + args.step_seconds
        out = warp(rows, lambda t: 1.0 if t < base else args.factor, total)
        phases = {
            "phase_1x": (0, base * 1000),
            "phase_step": (base * 1000, total * 1000),
        }
    elif args.mode == "cycle":
        T, lo, hi = args.seconds, args.low, args.high
        out = warp(rows, lambda t: lo + (hi - lo) * math.sin(math.pi * t / T), T)
        third = T * 1000 / 3
        phases = {
            "rise": (0, third),
            "peak": (third, 2 * third),
            "fall": (2 * third, 3 * third),
        }
    elif args.mode == "window":
        # the replayed window itself, so DGDR simulates exactly what is measured
        out = [r for r in rows if r["timestamp"] < args.seconds * 1000]
        phases = {}
    else:
        out = mismatch(
            rows, args.input_scale, args.max_input, args.max_output, args.rate_scale
        )
        phases = {}
    write(out, args.prefix, phases, args)


if __name__ == "__main__":
    main()
