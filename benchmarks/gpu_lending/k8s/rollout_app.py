# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rollout borrower: generates multi-turn trajectories on a lent GPU.

Each trajectory is a conversation whose context grows turn by turn, as an RL
rollout's does. Only a finished trajectory is useful work; one cut off by a
recall is lost. Progress goes to an append-only ledger on a volume that
outlives the pod, because the pod is deleted without warning on recall.

argv[1]: JSON AsyncEngineArgs. Environment: LEDGER_DIR (the ledger is
<LEDGER_DIR>/<pod name>.jsonl), ROLLOUT_CONCURRENCY, ROLLOUT_SEED.
"""

import asyncio
import json
import os
import random
import socket
import sys
import time
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.sampling_params import RequestOutputKind
from vllm.usage.usage_lib import UsageContext
from vllm.v1.engine.async_llm import AsyncLLM

CONTROL_DIR = Path(os.environ.get("SNAPSHOT_CONTROL_DIR", "/snapshot-control"))
WORDS = "state action reward goal step plan tool result error retry observe value policy search memory".split()


class Ledger:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.stream = open(path, "x")  # one ledger per pod; refuse to add to an earlier lease's file
        self.completed = self.in_flight = 0
        self.first_token = False

    def write(self, event, **fields):
        record = {"event": event, "wall_ns": time.time_ns(), "monotonic_ns": time.monotonic_ns(), **fields}
        self.stream.write(json.dumps(record) + "\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())


async def trajectory(engine, ledger, rng, number):
    turns, per_turn = rng.randint(4, 12), rng.randint(128, 384)
    history = f"Task {number}: " + " ".join(rng.choices(WORDS, k=rng.randint(400, 1200)))
    tokens = 0
    for turn in range(turns):
        params = SamplingParams(temperature=0.0, max_tokens=per_turn, min_tokens=per_turn, ignore_eos=True,
                                output_kind=RequestOutputKind.DELTA)
        prompt = history + f"\nObservation {turn}: " + " ".join(rng.choices(WORDS, k=64)) + "\nAction:"
        reply = ""
        async for output in engine.generate(prompt, params, f"traj-{number}-{turn}"):
            for choice in output.outputs:
                count = len(choice.token_ids)
                if count and not ledger.first_token:
                    ledger.first_token = True
                    ledger.write("first_token")
                tokens += count
                ledger.in_flight += count
                reply += choice.text
        history = prompt + reply
    ledger.in_flight -= tokens
    ledger.completed += tokens
    ledger.write("trajectory", number=number, turns=turns, tokens=tokens, in_flight_tokens=ledger.in_flight)


async def worker(engine, ledger, rng, counter):
    while True:
        counter[0] += 1
        await trajectory(engine, ledger, rng, counter[0])


async def heartbeat(ledger):
    while True:
        await asyncio.sleep(1.0)
        ledger.write("progress", completed_tokens=ledger.completed, in_flight_tokens=ledger.in_flight)


async def main():
    ledger = Ledger(Path(os.environ["LEDGER_DIR"]) / f"{socket.gethostname()}.jsonl")
    ledger.write("process_start")
    args = AsyncEngineArgs(**json.loads(sys.argv[1]))
    engine = AsyncLLM.from_engine_args(args, usage_context=UsageContext.LLM_CLASS)
    ledger.write("engine_ready")
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    CONTROL_DIR.joinpath("vllm-restore-ready").write_text("ready\n")
    rng, counter = random.Random(int(os.environ.get("ROLLOUT_SEED", "0"))), [0]
    workers = int(os.environ.get("ROLLOUT_CONCURRENCY", "32"))
    await asyncio.gather(heartbeat(ledger), *(worker(engine, ledger, rng, counter) for _ in range(workers)))


if __name__ == "__main__":
    asyncio.run(main())
