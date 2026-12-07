# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from dynamo.aisimulate.output.dgd.planner import (
    PlannerError,
    apply_planner,
    check_planner_config,
    planner_config,
    validate_planner,
)
from dynamo.aisimulate.output.dgd.renderers import base as base_module
from dynamo.aisimulate.output.dgd.renderers.base import (
    CandidateMaterializationError,
    DGDGenerationOptions,
)

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

_IMAGE = "ghcr.io/example/dynamo-planner:1.7.0"
_CANDIDATE = {"backend": "vllm", "model_name": "Qwen/Qwen3-32B"}


def _component(name: str, typ: str) -> dict:
    return {
        "name": name,
        "type": typ,
        "podTemplate": {"spec": {"containers": [{"name": "main"}]}},
    }


def _dgd(*workers: tuple[str, str]) -> dict:
    return {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "generated"},
        "spec": {
            "components": [_component("Frontend", "frontend")]
            + [_component(name, typ) for name, typ in workers]
        },
    }


def _by_name(dgd: dict) -> dict:
    return {c["name"]: c for c in dgd["spec"]["components"]}


def _planner_config(dgd: dict) -> dict:
    args = _by_name(dgd)["Planner"]["podTemplate"]["spec"]["containers"][0]["args"]
    assert args[0] == "--config"
    return json.loads(args[1])


def test_disaggregated_candidate_gets_planner_and_scaling_adapters() -> None:
    dgd = _dgd(("prefill", "prefill"), ("decode", "decode"))
    apply_planner(
        dgd,
        {"image": _IMAGE, "config": {"ttft_ms": 2000, "itl_ms": 25}},
        _CANDIDATE,
    )

    components = _by_name(dgd)
    planner = components["Planner"]
    assert planner["type"] == "planner"
    main = planner["podTemplate"]["spec"]["containers"][0]
    assert main["image"] == _IMAGE
    assert main["command"] == ["python3", "-m", "dynamo.planner"]
    assert _planner_config(dgd) == {
        "environment": "kubernetes",
        "mode": "disagg",
        "backend": "vllm",
        "model_name": "Qwen/Qwen3-32B",
        "ttft_ms": 2000,
        "itl_ms": 25,
    }
    # nvidia.com/v1beta1 opts in by presence; "enabled" fails strict decoding.
    assert components["prefill"]["scalingAdapter"] == {}
    assert components["decode"]["scalingAdapter"] == {}
    assert "scalingAdapter" not in components["Frontend"]


def test_aggregated_worker_is_scaled_as_decode() -> None:
    dgd = _dgd(("worker", "worker"))
    apply_planner(dgd, {"image": _IMAGE}, _CANDIDATE)

    worker = _by_name(dgd)["worker"]
    assert worker["type"] == "decode"
    assert worker["scalingAdapter"] == {}
    assert _planner_config(dgd)["mode"] == "agg"


def test_advisory_planner_does_not_scale_workers() -> None:
    dgd = _dgd(("prefill", "prefill"), ("decode", "decode"))
    apply_planner(dgd, {"image": _IMAGE, "config": {"advisory": True}}, _CANDIDATE)

    assert "scalingAdapter" not in _by_name(dgd)["decode"]
    assert "Planner" in _by_name(dgd)


@pytest.mark.parametrize(
    ("planner", "dgd", "match"),
    [
        ({"image": ""}, _dgd(("worker", "worker")), "planner.image"),
        ({"image": _IMAGE, "extra": 1}, _dgd(("worker", "worker")), "unknown fields"),
        ({"image": _IMAGE, "config": []}, _dgd(("worker", "worker")), "object"),
        (
            {"image": _IMAGE, "config": {"mode": "disagg"}},
            _dgd(("worker", "worker")),
            "does not match",
        ),
        (
            {"image": _IMAGE, "config": {"backend": "nope"}},
            _dgd(("worker", "worker")),
            "invalid planner config",
        ),
        (
            {"image": _IMAGE},
            _dgd(("worker", "worker"), ("Planner", "planner")),
            "already has a Planner",
        ),
    ],
)
def test_rejects(planner: dict, dgd: dict, match: str) -> None:
    with pytest.raises(PlannerError, match=match):
        apply_planner(dgd, planner, _CANDIDATE)


_DECODE_ONLY_LOAD = {
    "optimization_target": "load",
    "decode_scale_up_kv_rate": 90,
    "decode_scale_down_kv_rate": 50,
}


def test_decode_only_load_policy_passes_when_the_mode_is_inferred() -> None:
    # S026: without a mode the Request check must not assume disagg; an aggregated
    # Candidate has no prefill pool, so prefill thresholds are not required.
    planner = {"image": _IMAGE, "config": dict(_DECODE_ONLY_LOAD)}
    check_planner_config(planner)

    dgd = _dgd(("worker", "worker"))
    apply_planner(dgd, planner, _CANDIDATE)
    assert _planner_config(dgd)["mode"] == "agg"


def test_decode_only_load_policy_fails_the_disaggregated_candidate() -> None:
    planner = {"image": _IMAGE, "config": dict(_DECODE_ONLY_LOAD)}
    with pytest.raises(PlannerError, match="prefill_scale_up_queue_tokens"):
        apply_planner(
            dgd=_dgd(("p", "prefill"), ("d", "decode")),
            planner=planner,
            candidate=_CANDIDATE,
        )


def test_request_check_uses_an_explicit_mode() -> None:
    planner = {"image": _IMAGE, "config": {**_DECODE_ONLY_LOAD, "mode": "disagg"}}
    with pytest.raises(PlannerError, match="disagg: "):
        check_planner_config(planner)


_ESTIMATORS = json.loads(
    (
        Path(__file__).parent
        / "testdata"
        / "forward_pass_estimators_qwen3_32b_agg.json"
    ).read_text()
)


def _seeded_candidate(*roles: str) -> dict:
    agg = _ESTIMATORS["agg"]["config"]
    return {
        **_CANDIDATE,
        "forward_pass_estimators": {
            role: {"config": copy.deepcopy(agg)} for role in roles
        },
    }


def test_aggregated_candidate_seeds_the_planner_perf_model() -> None:
    fields = planner_config({"image": _IMAGE}, _seeded_candidate("agg"), "agg")

    [entry] = fields["ais_perf_model"]
    assert entry["worker_type"] == "aggregated"
    assert not {"systems_paths", "kv_block_size", "nextn"} & set(entry)
    assert (entry["model"], entry["system"], entry["tp"]) == (
        "Qwen/Qwen3-32B",
        "h100_sxm",
        4,
    )


def test_disaggregated_candidate_seeds_both_roles() -> None:
    dgd = _dgd(("prefill", "prefill"), ("decode", "decode"))
    apply_planner(dgd, {"image": _IMAGE}, _seeded_candidate("prefill", "decode"))

    entries = _planner_config(dgd)["ais_perf_model"]
    assert [e["worker_type"] for e in entries] == ["prefill", "decode"]


def test_request_perf_model_replaces_the_seed() -> None:
    own = [{**_ESTIMATORS["agg"]["config"], "worker_type": "aggregated", "tp": 4}]
    own[0].pop("systems_paths")
    fields = planner_config(
        {"image": _IMAGE, "config": {"ais_perf_model": own}},
        _seeded_candidate("agg"),
        "agg",
    )
    assert fields["ais_perf_model"] == own


# 64 is what the search used; 16 is a worker args override applied after rendering.
@pytest.mark.parametrize("block_size", [64, 16])
def test_seeded_planner_is_ready_before_any_observation(block_size) -> None:
    pytest.importorskip("aisim_core")
    from dynamo.planner.config.planner_config import PlannerConfig
    from dynamo.planner.core.perf_model.ais_adapter import PlannerEnginePerfModel
    from dynamo.planner.core.types import EngineCapabilities

    fields = planner_config(
        {"image": _IMAGE, "config": {"optimization_target": "sla"}},
        _seeded_candidate("agg"),
        "agg",
    )
    # Limits as the u8 worker registered them (Qwen3-32B TP4, H100).
    caps = EngineCapabilities(
        num_gpu=4,
        max_num_batched_tokens=8192,
        max_num_seqs=512,
        max_kv_tokens=862208,
        context_length=131072,
        kv_cache_block_size=block_size,
    )
    model = PlannerEnginePerfModel(
        worker_type="aggregated",
        config=PlannerConfig.model_validate(fields),
        capabilities=caps,
    )
    diagnostics = model._engine_diagnostics()
    assert diagnostics["readiness"] == "ready"
    assert diagnostics["retained_observations"] == 0


def test_candidate_without_estimators_is_not_seeded() -> None:
    assert "ais_perf_model" not in planner_config({"image": _IMAGE}, _CANDIDATE, "agg")


def test_validate_planner_accepts_image_only() -> None:
    assert validate_planner({"image": _IMAGE}) == {"image": _IMAGE}


def test_patch_manifest_adds_planner_or_fails_the_candidate(monkeypatch) -> None:
    monkeypatch.setattr(base_module, "_materialize_dgd", lambda dgd, **_kwargs: dgd)
    candidate = SimpleNamespace(config={"backend": "vllm", "backend_version": "0.20.1"})

    def render(planner):
        options = DGDGenerationOptions(
            runtime_image="nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0",
            num_gpus_per_node=8,
            planner=planner,
        )
        return yaml.safe_load(
            base_module.patch_dgd_manifest(
                yaml.safe_dump(_dgd(("prefill", "prefill"), ("decode", "decode"))),
                candidate,
                options,
                dgd_name="sweeper-dgd",
            )
        )

    assert "Planner" in _by_name(render({"image": _IMAGE}))
    with pytest.raises(CandidateMaterializationError, match="cannot add the Planner"):
        render({"image": _IMAGE, "config": {"mode": "agg"}})
