# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import copy
import json
from types import SimpleNamespace

import pytest
import yaml

from dynamo.aisimulate.output.dgd.cluster_profile import (
    ClusterProfileError,
    apply_cluster_profile,
    validate_cluster_profile,
)
from dynamo.aisimulate.output.dgd.renderers import base as base_module
from dynamo.aisimulate.output.dgd.renderers.base import (
    CandidateMaterializationError,
    DGDGenerationOptions,
)

pytestmark = [pytest.mark.pre_merge, pytest.mark.unit, pytest.mark.gpu_0]

# Shape of examples/dgdr-planner/env/aws-dev-02/cluster-profile.yaml.
_PROFILE = {
    "all": {
        "env": [{"name": "HF_HOME", "value": "/cache"}],
        "volumes": [
            {
                "name": "model-cache",
                "persistentVolumeClaim": {"claimName": "model-cache"},
            }
        ],
        "volumeMounts": [{"name": "model-cache", "mountPath": "/cache"}],
        "tolerations": [
            {"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}
        ],
    },
    "workers": {
        "env": [{"name": "FI_PROVIDER", "value": "efa"}],
        "resourcesPerGpu": {
            "limits": {"vpc.amazonaws.com/efa": "4", "cpu": "6", "memory": "50Gi"},
            "requests": {"vpc.amazonaws.com/efa": "4"},
        },
        "securityContext": {"capabilities": {"add": ["IPC_LOCK", "SYS_RESOURCE"]}},
        "volumes": [
            {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "16Gi"}}
        ],
        "volumeMounts": [{"name": "shm", "mountPath": "/dev/shm"}],
    },
    "vllm": {"kvConnectorExtraConfig": {"backends": ["LIBFABRIC"]}},
}


def _worker(name: str, role: str, gpus: int, **container) -> dict:
    main = {
        "name": "main",
        "args": [
            "--kv-transfer-config",
            json.dumps({"kv_connector": "NixlConnector", "kv_role": role}),
        ],
        "resources": {
            "limits": {"nvidia.com/gpu": str(gpus)},
            "requests": {"nvidia.com/gpu": str(gpus)},
        },
    }
    main.update(container)
    return {
        "name": name,
        "type": name,
        "podTemplate": {"spec": {"containers": [main]}},
    }


def _dgd(prefill_gpus: int = 4, **decode_container) -> dict:
    return {
        "apiVersion": "nvidia.com/v1beta1",
        "kind": "DynamoGraphDeployment",
        "metadata": {"name": "generated"},
        "spec": {
            "components": [
                {
                    "name": "Frontend",
                    "type": "frontend",
                    "podTemplate": {"spec": {"containers": [{"name": "main"}]}},
                },
                _worker("prefill", "kv_producer", prefill_gpus),
                _worker("decode", "kv_consumer", 4, **decode_container),
            ]
        },
    }


def _components(dgd: dict) -> dict:
    return {c["name"]: c for c in dgd["spec"]["components"]}


def _main(component: dict) -> dict:
    return component["podTemplate"]["spec"]["containers"][0]


def test_profile_adds_fabric_cache_and_shm_to_workers() -> None:
    dgd = _dgd()
    apply_cluster_profile(dgd, _PROFILE, "vllm")

    decode = _components(dgd)["decode"]
    main = _main(decode)
    assert main["resources"]["limits"] == {
        "nvidia.com/gpu": "4",
        "vpc.amazonaws.com/efa": "16",
        "cpu": "24",
        "memory": "200Gi",
    }
    assert main["resources"]["requests"]["vpc.amazonaws.com/efa"] == "16"
    assert {e["name"] for e in main["env"]} == {"HF_HOME", "FI_PROVIDER"}
    assert main["securityContext"]["capabilities"]["add"] == [
        "IPC_LOCK",
        "SYS_RESOURCE",
    ]
    assert [m["mountPath"] for m in main["volumeMounts"]] == ["/cache", "/dev/shm"]
    assert [v["name"] for v in decode["podTemplate"]["spec"]["volumes"]] == [
        "model-cache",
        "shm",
    ]
    kv = json.loads(main["args"][main["args"].index("--kv-transfer-config") + 1])
    assert kv == {
        "kv_connector": "NixlConnector",
        "kv_role": "kv_consumer",
        "kv_connector_extra_config": {"backends": ["LIBFABRIC"]},
    }


def test_frontend_gets_only_the_all_section() -> None:
    dgd = _dgd()
    apply_cluster_profile(dgd, _PROFILE, "vllm")

    frontend = _components(dgd)["Frontend"]
    main = _main(frontend)
    assert [e["name"] for e in main["env"]] == ["HF_HOME"]
    assert "resources" not in main and "securityContext" not in main
    assert (
        frontend["podTemplate"]["spec"]["tolerations"] == _PROFILE["all"]["tolerations"]
    )


# Request-trace recording as the aws-dev-02 profile sets it.
_TRACES = {
    "annotations": {"nvidia.com/deployment-strategy": "Recreate"},
    "env": [
        {
            "name": "DYN_POD_NAME",
            "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}},
        },
        {"name": "DYN_REQUEST_TRACE", "value": "1"},
        {
            "name": "DYN_REQUEST_TRACE_FILE_PATH",
            "value": "/trace/segments/$(DYN_POD_NAME)/req",
        },
    ],
    "volumes": [
        {"name": "trace", "persistentVolumeClaim": {"claimName": "request-traces"}}
    ],
    "volumeMounts": [{"name": "trace", "mountPath": "/trace"}],
}


def test_frontend_section_reaches_only_frontends() -> None:
    dgd = _dgd()
    apply_cluster_profile(dgd, {**_PROFILE, "frontend": _TRACES}, "vllm")

    components = _components(dgd)
    frontend = _main(components["Frontend"])
    assert [e["name"] for e in frontend["env"]] == [
        "HF_HOME",
        "DYN_POD_NAME",
        "DYN_REQUEST_TRACE",
        "DYN_REQUEST_TRACE_FILE_PATH",
    ]
    assert {"name": "trace", "mountPath": "/trace"} in frontend["volumeMounts"]
    strategy = {"nvidia.com/deployment-strategy": "Recreate"}
    assert components["Frontend"]["podTemplate"]["metadata"]["annotations"] == strategy
    for worker in ("prefill", "decode"):
        assert "metadata" not in components[worker]["podTemplate"]
        main = _main(components[worker])
        assert not any(e["name"].startswith("DYN_REQUEST_TRACE") for e in main["env"])
        assert all(m["name"] != "trace" for m in main["volumeMounts"])


def test_per_gpu_resources_scale_with_tensor_parallelism() -> None:
    dgd = _dgd(prefill_gpus=2)
    apply_cluster_profile(dgd, _PROFILE, "vllm")

    limits = _main(_components(dgd)["prefill"])["resources"]["limits"]
    assert limits["vpc.amazonaws.com/efa"] == "8"
    assert limits["memory"] == "100Gi"


def test_candidate_values_win_over_the_profile() -> None:
    dgd = _dgd(env=[{"name": "HF_HOME", "value": "/models"}])
    _main(_components(dgd)["decode"])["resources"]["limits"]["cpu"] = "32"
    apply_cluster_profile(dgd, _PROFILE, "vllm")

    main = _main(_components(dgd)["decode"])
    assert {e["name"]: e["value"] for e in main["env"]}["HF_HOME"] == "/models"
    assert main["resources"]["limits"]["cpu"] == "32"
    assert main["resources"]["limits"]["nvidia.com/gpu"] == "4"


def test_workers_get_a_node_local_compile_cache() -> None:
    cache = {"name": "compile-cache", "mountPath": "/hostcache"}
    init = {"name": "cache-dir", "image": "busybox", "command": ["sh", "-c", "true"]}
    profile = {
        "workers": {
            "env": [{"name": "VLLM_CACHE_ROOT", "value": "/hostcache/vllm"}],
            "initContainers": [init],
            "volumes": [
                {"name": "compile-cache", "hostPath": {"path": "/var/cache/x"}}
            ],
            "volumeMounts": [cache],
        }
    }
    dgd = _dgd()
    pods = _components(dgd)
    pods["decode"]["podTemplate"]["spec"]["initContainers"] = [
        {"name": "cache-dir", "image": "own"}
    ]
    apply_cluster_profile(dgd, profile, "vllm")

    prefill = pods["prefill"]["podTemplate"]["spec"]
    assert prefill["initContainers"] == [init]
    assert cache in _main(pods["prefill"])["volumeMounts"]
    # a Candidate's own init container of the same name wins
    assert pods["decode"]["podTemplate"]["spec"]["initContainers"] == [
        {"name": "cache-dir", "image": "own"}
    ]
    assert "initContainers" not in pods["Frontend"]["podTemplate"]["spec"]


def test_applying_twice_changes_nothing() -> None:
    once = _dgd()
    apply_cluster_profile(once, _PROFILE, "vllm")
    twice = copy.deepcopy(once)
    apply_cluster_profile(twice, _PROFILE, "vllm")

    assert twice == once


def test_kv_transport_is_vllm_only() -> None:
    dgd = _dgd()
    apply_cluster_profile(dgd, _PROFILE, "sglang")

    args = _main(_components(dgd)["decode"])["args"]
    assert "kv_connector_extra_config" not in args[1]


def test_patch_manifest_applies_profile_and_rejects_bad_ones(monkeypatch) -> None:
    monkeypatch.setattr(base_module, "_materialize_dgd", lambda dgd, **_kwargs: dgd)
    candidate = SimpleNamespace(config={"backend": "vllm", "backend_version": "0.20.1"})

    def render(profile):
        options = DGDGenerationOptions(
            runtime_image="nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0",
            num_gpus_per_node=8,
            cluster_profile=profile,
        )
        return yaml.safe_load(
            base_module.patch_dgd_manifest(
                yaml.safe_dump(_dgd()), candidate, options, dgd_name="sweeper-dgd"
            )
        )

    rendered = render(_PROFILE)
    assert (
        _main(_components(rendered)["decode"])["resources"]["limits"][
            "vpc.amazonaws.com/efa"
        ]
        == "16"
    )
    with pytest.raises(CandidateMaterializationError, match="unknown cluster profile"):
        render({"fabric": {}})
    with pytest.raises(CandidateMaterializationError, match="resourcesPerGpu value"):
        render({"workers": {"resourcesPerGpu": {"limits": {"memory": "1.5Gi"}}}})


def test_profile_lead_time_reaches_the_planner_unless_the_request_sets_it(
    monkeypatch,
) -> None:
    monkeypatch.setattr(base_module, "_materialize_dgd", lambda dgd, **_kwargs: dgd)
    candidate = SimpleNamespace(
        config={"backend": "vllm", "backend_version": "0.20.1", "model_name": "m"}
    )
    profile = {**_PROFILE, "planner": {"scaleUpLeadSeconds": 540}}

    def planner_args(config):
        options = DGDGenerationOptions(
            runtime_image="nvcr.io/nvidia/ai-dynamo/vllm-runtime:1.5.0",
            num_gpus_per_node=8,
            cluster_profile=profile,
            planner={"image": "planner:1", "config": config},
        )
        rendered = yaml.safe_load(
            base_module.patch_dgd_manifest(
                yaml.safe_dump(_dgd()), candidate, options, dgd_name="sweeper-dgd"
            )
        )
        args = _main(_components(rendered)["Planner"])["args"]
        return json.loads(args[1])

    assert planner_args({})["scale_up_lead_seconds"] == 540
    assert planner_args({"scale_up_lead_seconds": 60})["scale_up_lead_seconds"] == 60


@pytest.mark.parametrize(
    "planner", [{"scaleUpLeadSeconds": -1}, {"scaleUpLeadSeconds": "9m"}, {"x": 1}]
)
def test_bad_planner_section_is_rejected(planner) -> None:
    with pytest.raises(ClusterProfileError, match="planner"):
        validate_cluster_profile({"planner": planner})


@pytest.mark.parametrize("annotations", [["x"], {"a": 1}])
def test_bad_annotations_are_rejected(annotations) -> None:
    with pytest.raises(ClusterProfileError, match="annotations"):
        validate_cluster_profile({"frontend": {"annotations": annotations}})


def test_capacity_annotates_the_candidate() -> None:
    dgd = {"spec": {"components": [{"name": "Frontend", "type": "frontend"}]}}
    dgd["spec"]["components"][0]["podTemplate"] = {
        "spec": {"containers": [{"name": "main"}]}
    }
    apply_cluster_profile(dgd, {"capacity": {"gpusPerNode": 8}}, "vllm")
    assert dgd["metadata"]["annotations"] == {"nvidia.com/dgdr-node-gpus": "8"}


@pytest.mark.parametrize(
    "capacity", [[], {"gpusPerNode": 0}, {"gpusPerNode": "8"}, {"gpus": 8}]
)
def test_bad_capacity_is_rejected(capacity) -> None:
    with pytest.raises(ClusterProfileError, match="capacity"):
        validate_cluster_profile({"capacity": capacity})
