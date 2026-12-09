"""Replay a Mooncake-style trace (timestamp ms, input_length, output_length, hash_ids) against an
OpenAI-compatible endpoint, preserving arrival times and prefix sharing, and record per-request
TTFT / ITL. Prompt text: one fixed 64-token block per hash id, so equal prefixes produce equal text.

python3 replay.py TRACE URL OUT.jsonl --model M --tokenizer M [--speedup 1] [--limit N] [--block 64]
Evaluation only.
"""
import argparse, asyncio, json, random, time

import aiohttp


def build_blocks(tok, block):
    # Single-token words with a leading space re-tokenize stably when concatenated.
    vocab = tok.get_vocab()
    words = [
        w
        for w, i in vocab.items()
        if w.startswith("Ġ")
        and w[1:].isalpha()
        and w[1:].islower()
        and 3 <= len(w) <= 8
    ]
    words = sorted(words)
    cache = {}

    def text_for(h):
        if h not in cache:
            rng = random.Random(h)
            cache[h] = "".join(
                rng.choice(words).replace("Ġ", " ") for _ in range(block)
            )
        return cache[h]

    return text_for


async def one(session, url, model, rec, prompt, out, t_sched, t0):
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": rec["output_length"],
        "min_tokens": rec["output_length"],
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
    }
    start = time.perf_counter()
    times, usage, err = [], None, None
    try:
        async with session.post(url + "/v1/completions", json=body) as r:
            if r.status != 200:
                err = f"HTTP {r.status}: {(await r.text())[:200]}"
            else:
                async for raw in r.content:
                    line = raw.decode().strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    j = json.loads(data)
                    if j.get("usage"):
                        usage = j["usage"]
                    if j.get("choices") and j["choices"][0].get("text"):
                        times.append(time.perf_counter())
    except Exception as e:  # record, keep replaying
        err = repr(e)[:200]
    end = time.perf_counter()
    res = {
        "id": rec.get("i"),
        "sched_s": t_sched,
        "lag_s": round(start - t0 - t_sched, 3),
        "isl_trace": rec["input_length"],
        "osl_trace": rec["output_length"],
        "error": err,
        "prompt_tokens": usage and usage.get("prompt_tokens"),
        "completion_tokens": usage and usage.get("completion_tokens"),
        "ttft_ms": round((times[0] - start) * 1000, 2) if times else None,
        "itl_ms": round((times[-1] - times[0]) * 1000 / (len(times) - 1), 3)
        if len(times) > 1
        else None,
        "e2e_ms": round((end - start) * 1000, 1),
        "chunks": len(times),
        "end_s": round(end - t0, 3),
    }
    out.write(json.dumps(res) + "\n")
    out.flush()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--model", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    text_for = build_blocks(tok, a.block)
    recs = [json.loads(l) for l in open(a.trace)]
    for i, r in enumerate(recs):
        r["i"] = i
    if a.limit:
        recs = recs[: a.limit]
    conn = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=1800)
    async with aiohttp.ClientSession(connector=conn, timeout=timeout) as s:
        with open(a.out, "w") as out:
            t0 = time.perf_counter()
            tasks = []
            for r in recs:
                ts = r["timestamp"] / 1000 / a.speedup
                prompt = "".join(text_for(h) for h in r["hash_ids"])
                delay = t0 + ts - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                tasks.append(
                    asyncio.create_task(one(s, a.url, a.model, r, prompt, out, ts, t0))
                )
            await asyncio.gather(*tasks)
    print(
        json.dumps(
            {"requests": len(recs), "wall_s": round(time.perf_counter() - t0, 1)}
        )
    )


if __name__ == "__main__":
    asyncio.run(main())
