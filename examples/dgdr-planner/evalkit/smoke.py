"""Evaluation only. Smoke test against a Dynamo frontend: one non-streaming chat request, one
streaming chat request, and one completion whose prompt fills the context (LONG_TOKENS, e.g. the
model's max context minus the output). Prints one JSON line per request.
python3 smoke.py URL MODEL LONG_TOKENS"""
import json, sys, time, urllib.request

url = sys.argv[1].rstrip("/")
model = sys.argv[2]
n_long = int(sys.argv[3])


def post(path, body, stream=False):
    req = urllib.request.Request(
        url + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    r = urllib.request.urlopen(req, timeout=900)
    if not stream:
        return json.loads(r.read()), time.perf_counter() - t0, None
    chunks, first, text = 0, None, ""
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
            continue
        j = json.loads(line[5:])
        d = j["choices"][0].get("delta", {}) if j.get("choices") else {}
        if d.get("content"):
            chunks += 1
            text += d["content"]
            first = first or time.perf_counter() - t0
    return {"text": text, "chunks": chunks}, time.perf_counter() - t0, first


models = json.loads(urllib.request.urlopen(url + "/v1/models", timeout=30).read())
print(json.dumps({"check": "models", "ids": [m["id"] for m in models["data"]]}))
msg = [{"role": "user", "content": "In one sentence, what is a GPU? /no_think"}]
r, dt, _ = post(
    "/v1/chat/completions",
    {"model": model, "messages": msg, "max_tokens": 60, "stream": False},
)
print(
    json.dumps(
        {
            "check": "non_streaming",
            "ok": bool(r["choices"][0]["message"]["content"]),
            "usage": r.get("usage"),
            "text": r["choices"][0]["message"]["content"][:200],
            "s": round(dt, 2),
        }
    )
)
r, dt, first = post(
    "/v1/chat/completions",
    {"model": model, "messages": msg, "max_tokens": 60, "stream": True},
    stream=True,
)
print(
    json.dumps(
        {
            "check": "streaming",
            "ok": r["chunks"] > 1,
            "chunks": r["chunks"],
            "ttft_s": round(first or -1, 3),
            "text": r["text"][:200],
            "s": round(dt, 2),
        }
    )
)
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(model)
base = "The quick brown fox jumps over the lazy dog while the river flows past old stone bridges and quiet fields. "
ids = tok(base)["input_ids"]
reps = n_long // len(ids) + 1
prompt = (
    tok.decode((ids * reps)[:n_long])
    + "\nQuestion: what animal jumps over the dog? Answer in three words."
)
n = len(tok(prompt)["input_ids"])
r, dt, _ = post(
    "/v1/completions",
    {"model": model, "prompt": prompt, "max_tokens": 16, "stream": False},
)
print(
    json.dumps(
        {
            "check": "long_prompt",
            "prompt_tokens_local": n,
            "usage": r.get("usage"),
            "ok": bool(r["choices"][0]["text"]),
            "text": r["choices"][0]["text"][:120],
            "s": round(dt, 2),
        }
    )
)
