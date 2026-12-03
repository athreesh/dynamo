"""Synthetic 'my workload' trace in dynamo.request.trace.v1 (request_end records).

Agentic/RAG shape: a 1.5k-token system prompt shared by everyone, sessions of
several turns that each re-send the growing conversation, Poisson session starts.
"""
import gzip, json, math, random, sys

def main(out, minutes=10.0, session_rate=0.6, seed=7, block=64):
    rng = random.Random(seed)
    origin = 1_796_200_000_000
    sys_blocks = list(range(1, 1 + 1536 // block))           # shared prefix
    next_hash = 10_000
    rows, t = [], 0.0
    horizon = minutes * 60_000
    sid = 0
    while True:
        t += rng.expovariate(session_rate) * 1000
        if t > horizon: break
        sid += 1
        turns = rng.randint(3, 8)
        ctx = []                                               # per-session blocks
        doc_tokens = int(min(24000, max(1500, rng.lognormvariate(math.log(5000), 0.6))))
        for _ in range(doc_tokens // block):
            ctx.append(next_hash); next_hash += 1
        tt = t
        for turn in range(turns):
            user = rng.randint(60, 400) // block + 1
            for _ in range(user):
                ctx.append(next_hash); next_hash += 1
            hashes = sys_blocks + ctx
            isl = len(hashes) * block
            if isl > 32000: break
            osl = int(min(1500, max(40, rng.lognormvariate(math.log(280), 0.7))))
            rows.append({
                "schema": "dynamo.request.trace.v1",
                "event_type": "request_end",
                "event_time_unix_ms": int(origin + tt + 2000),
                "request": {
                    "request_id": f"s{sid}-t{turn}",
                    "request_received_ms": int(origin + tt),
                    "output_tokens": osl,
                    "replay": {"trace_block_size": block, "input_length": isl,
                               "input_sequence_hashes": hashes},
                },
            })
            for _ in range(osl // block + 1):                 # answer joins context
                ctx.append(next_hash); next_hash += 1
            tt += rng.uniform(4, 20) * 1000                    # think + tool time
    rows.sort(key=lambda r: r["request"]["request_received_ms"])
    with gzip.open(out, "wt") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    isl = sorted(r["request"]["replay"]["input_length"] for r in rows)
    osl = sorted(r["request"]["output_tokens"] for r in rows)
    span = (rows[-1]["request"]["request_received_ms"] - rows[0]["request"]["request_received_ms"]) / 1000
    print(json.dumps({"requests": len(rows), "sessions": sid, "span_s": round(span),
        "rps": round(len(rows)/span, 2), "isl_p50": isl[len(isl)//2], "isl_p90": isl[int(len(isl)*.9)],
        "osl_p50": osl[len(osl)//2], "osl_p90": osl[int(len(osl)*.9)]}))

if __name__ == "__main__":
    main(sys.argv[1])
