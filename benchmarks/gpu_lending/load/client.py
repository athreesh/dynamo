# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP client for the serving app's streaming completions route."""

import json
import random
import time
import urllib.request


WORDS = "the of and to in is that for it as was with be by on not this are or from at which but have".split()


def prompt(rng, tokens):
    """A prompt of about tokens tokens: one common word each. The runbook
    records the check of this against the served model's tokenizer."""
    return " ".join(rng.choices(WORDS, k=max(1, tokens)))


def sender(session, seed=0):
    """The gateway's send(ip, request, context_tokens) over one HTTP session."""
    rng = random.Random(seed)

    async def send(ip, request, context_tokens):
        await http_send(session, ip, request, prompt(rng, context_tokens))

    return send


async def http_send(session, ip, request, text):
    """Fill request from one streamed completion; any error leaves ok False."""
    body = {"prompt": text, "max_tokens": request.tokens_wanted, "stream": True}
    async with session.post(f"http://{ip}:8000/v1/completions", json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: {"):
                continue
            message = json.loads(line[6:])
            if message.get("usage"):
                request.tokens, request.ok = message["usage"]["completion_tokens"], True
            else:
                request.last_s = time.monotonic()
                request.first_s = request.first_s or request.last_s


def http_probe(ip, timeout_s):
    """One short streamed completion, blocking; returns at its first chunk."""
    body = json.dumps({"prompt": "ready?", "max_tokens": 4, "stream": True}).encode()
    request = urllib.request.Request(
        f"http://{ip}:8000/v1/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        for line in response:
            if line.startswith(b"data: {"):
                return
    raise RuntimeError("stream ended without a token")
