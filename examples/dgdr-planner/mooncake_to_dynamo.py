"""Convert a Mooncake trace (JSONL: timestamp ms, input_length, output_length, hash_ids)
into a Dynamo request trace that DGDR v1beta2 can replay.

    python mooncake_to_dynamo.py in.jsonl out.jsonl.gz [--block-size 512] [--origin-ms 1796200000000]
"""
import argparse, gzip, json


def convert(src, dst, block_size, origin_ms):
    opener = gzip.open if src.endswith(".gz") else open
    rows = []
    with opener(src, "rt") as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            received = origin_ms + int(r["timestamp"])
            rows.append({
                "schema": "dynamo.request.trace.v1",
                "event_type": "request_end",
                "event_time_unix_ms": received,
                "request": {
                    "request_id": str(r.get("request_id", i)),
                    "request_received_ms": received,
                    "output_tokens": int(r["output_length"]),
                    "replay": {"trace_block_size": block_size,
                               "input_length": int(r["input_length"]),
                               "input_sequence_hashes": [int(h) for h in r["hash_ids"]]},
                },
            })
    rows.sort(key=lambda r: r["request"]["request_received_ms"])
    with gzip.open(dst, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src"); p.add_argument("dst")
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--origin-ms", type=int, default=1_796_200_000_000)
    a = p.parse_args()
    print(convert(a.src, a.dst, a.block_size, a.origin_ms), "requests")
