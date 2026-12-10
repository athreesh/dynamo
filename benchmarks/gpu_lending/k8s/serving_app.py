# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Streaming vLLM server for the lending benchmark.

Follows the Snapshot vLLM guide app's pod contract (ready-for-snapshot,
restore-complete, vllm-restore-ready) but serves POST /v1/completions as an
OpenAI-style server-sent event stream, so a client can measure TTFT and TPOT.
One deliberate difference from a production server: every completion runs to
exactly max_tokens (EOS is ignored), so the load generator controls length.

argv[1]: JSON AsyncEngineArgs. LENDING_CHECKPOINT=1 parks the engine for a
checkpoint after start-up; otherwise it serves immediately (cold start).
"""

import asyncio
import contextlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.usage.usage_lib import UsageContext
from vllm.v1.engine.async_llm import AsyncLLM

CONTROL_DIR = Path(os.environ.get("SNAPSHOT_CONTROL_DIR", "/snapshot-control"))
BOOT_ID = uuid4().hex


@contextlib.contextmanager
def phase(name):
    def emit(event, **extra):
        record = dict(phase=name, event=event, wall_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                      pid=os.getpid(), boot_id=BOOT_ID, **extra)
        line = json.dumps(record)
        with contextlib.suppress(OSError), CONTROL_DIR.joinpath("phase-events.jsonl").open("a") as stream:
            stream.write(line + "\n")
        print("LEND_PHASE " + line, flush=True)

    start = time.monotonic_ns()
    emit("begin")
    try:
        yield
    except BaseException:
        emit("end", success=False, elapsed_ns=time.monotonic_ns() - start)
        raise
    emit("end", success=True, elapsed_ns=time.monotonic_ns() - start)


class CompletionRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_tokens: int = Field(default=64, ge=1, le=8192)
    model: str = "default"
    stream: bool = True


def sse(payload):
    return f"data: {json.dumps(payload)}\n\n"


async def stream_completion(engine, request):
    params = SamplingParams(temperature=0.0, max_tokens=request.max_tokens, min_tokens=request.max_tokens,
                            ignore_eos=True, output_kind=RequestOutputKind.DELTA)
    base = {"id": f"cmpl-{uuid4().hex}", "object": "text_completion", "created": int(time.time()),
            "model": request.model}
    prompt_tokens = completion_tokens = 0
    async for output in engine.generate(request.prompt, params, base["id"]):
        prompt_tokens = len(output.prompt_token_ids or []) or prompt_tokens
        for choice in output.outputs:
            if choice.token_ids:
                completion_tokens += len(choice.token_ids)
                yield sse({**base, "choices": [{"index": 0, "text": choice.text, "finish_reason": None}]})
    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
             "total_tokens": prompt_tokens + completion_tokens}
    yield sse({**base, "choices": [{"index": 0, "text": "", "finish_reason": "length"}], "usage": usage,
               "boot_id": BOOT_ID})
    yield "data: [DONE]\n\n"


async def serve(engine):
    app = FastAPI()

    @app.get("/health")
    async def health():
        await engine.check_health()
        return {"ok": True, "boot_id": BOOT_ID}

    @app.post("/v1/completions")
    async def completions(request: CompletionRequest):
        if not request.stream:
            raise HTTPException(status_code=400, detail="only stream=true is supported")
        return StreamingResponse(stream_completion(engine, request), media_type="text/event-stream")

    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=8000, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        if task.done():
            await task
            raise RuntimeError("API stopped before startup")
        await asyncio.sleep(0.05)
    with phase("api_listening"):
        CONTROL_DIR.joinpath("vllm-restore-ready").write_text("ready\n")
    await task


async def warm(engine, tag):
    params = SamplingParams(temperature=0.0, max_tokens=8)
    async for _ in engine.generate("Reply with one word: ready", params, f"{tag}-{uuid4().hex}"):
        pass


async def main():
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("ready-for-snapshot", "vllm-restore-ready"):
        CONTROL_DIR.joinpath(name).unlink(missing_ok=True)
    args = {"enable_sleep_mode": True, **json.loads(sys.argv[1])}
    with phase("engine_init"):
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**args), usage_context=UsageContext.LLM_CLASS)
    with phase("first_inference"):
        await warm(engine, "preflight")
    if os.environ.get("LENDING_CHECKPOINT") != "1":
        await serve(engine)
        return
    with phase("pause_generation"):
        await engine.pause_generation()
    with phase("release_kv_cache"):
        await engine.release_kv_cache_memory()
    CONTROL_DIR.joinpath("ready-for-snapshot").write_text("ready\n")
    while not CONTROL_DIR.joinpath("restore-complete").exists():
        await asyncio.sleep(0.2)
    try:
        with phase("wake"):
            await engine.wake_up()
        with phase("resume_generation"):
            await engine.resume_generation()
        await engine.check_health()
        await serve(engine)
    except Exception:
        CONTROL_DIR.joinpath("vllm-restore-error").write_text(traceback.format_exc())
        raise


if __name__ == "__main__":
    asyncio.run(main())
    os._exit(0)
