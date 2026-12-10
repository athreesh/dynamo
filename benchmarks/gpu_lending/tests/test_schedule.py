# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools

import pytest

from benchmarks.gpu_lending.harvest.demand import concurrency
from benchmarks.gpu_lending.load.schedule import RateBlock, fit, read_lengths, read_schedule, thin_to_pool


def test_fit_shortens_only_the_context_and_rejects_an_impossible_output():
    assert fit(1000, 100) == (1000, 100)
    assert fit(7999, 1500) == (8192 - 1500 - 64, 1500)
    assert fit(100, 8127) == (1, 8127)  # the longest output that still leaves one prompt token
    with pytest.raises(ValueError, match="cannot fit"):
        fit(100, 8128)
    with pytest.raises(ValueError):
        fit(100, 8192)


def test_read_lengths_excludes_rows_that_cannot_fit(tmp_path):
    path = tmp_path / "lengths.csv"
    path.write_text("928,41\n3830,342\n100,8192\n50,8128\n")
    assert read_lengths(path) == ([(928, 41), (3830, 342)], 2)


def test_client_prompt_has_the_requested_word_count():
    import random

    from benchmarks.gpu_lending.load.client import prompt

    assert len(prompt(random.Random(0), 500).split()) == 500 and len(prompt(random.Random(0), 0).split()) == 1


def test_thinning_scales_the_peak_to_the_pool_and_keeps_the_shape():
    # 100 requests/s for 60 s, then a 300 requests/s burst for 20 s; each request holds a slot for 2 s.
    quiet = [(i / 100, 500, 50) for i in range(6000)]
    burst = [(60 + i / 300, 500, 50) for i in range(6000)]
    arrivals = quiet + burst
    service = [2.0] * len(arrivals)
    kept, keep = thin_to_pool(arrivals, service, replicas=8, capacity_rps=3.0, headroom=0.2, seed=1)
    # Demand counts requests overlapping each second, so a 2 s request started mid-second
    # counts in three: the burst peaks near 900. The pool should see 8 / 1.2 x 3 x 2 = 40.
    peak = max(concurrency([a[0] for a in kept], [2.0] * len(kept)))
    assert 38 <= peak <= 40  # the thinned trace's own peak, not a proportional guess
    assert 0.6 * 40 / 900 < keep < 40 / 900  # below proportional: a sample's peak sits above its mean
    quiet_kept = sum(1 for a in kept if a[0] < 60)
    assert quiet_kept / len(kept) == pytest.approx(0.5, abs=0.08)  # both halves had 6000 requests
    assert kept == sorted(kept) and all(a in arrivals for a in kept)
    again, _ = thin_to_pool(arrivals, service, replicas=8, capacity_rps=3.0, headroom=0.2, seed=1)
    assert again == kept
    assert thin_to_pool([], [], 8, 3.0) == ([], 1.0)
    assert thin_to_pool(arrivals[:10], service[:10], 8, 3.0)[1] == 1.0  # never adds load


def test_rate_block_follows_a_rate_change_and_stops():
    block = RateBlock([(100, 10)], rate_rps=10.0, seed=3)
    first = list(itertools.islice(block, 2000))
    assert first[-1][0] / 2000 == pytest.approx(0.1, rel=0.1) and first[0][1:] == (100, 10)
    block.rate_rps = 40.0
    iterator = iter(block)
    faster = list(itertools.islice(iterator, 2000))
    assert faster[-1][0] / 2000 == pytest.approx(0.025, rel=0.1)
    block.stop()
    assert list(iterator) == []


def test_read_schedule(tmp_path):
    path = tmp_path / "window.csv"
    path.write_text("0.25,928,41\n1.5,3830,342\n")
    assert read_schedule(path) == [(0.25, 928, 41), (1.5, 3830, 342)]
