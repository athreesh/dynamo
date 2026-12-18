# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pod manifests for serving replicas and borrowers.

One template covers three roles so every arm uses the same streaming server:
a cold-start pod, a checkpoint source parked for a Snapshot capture, and a
pod restored from a PodSnapshot.
"""

import json

IMAGE = (
    "vllm/vllm-openai:v0.31.0-ubuntu2404"
    "@sha256:3fb023cc987cc7c2bca7ca14c1e0aff5ae06bd9431bf07773731ce7e8a682460"
)
RESTORE_ANNOTATION = "nvidia.com/restore-from"
READY_FOR_SNAPSHOT = "ready-for-snapshot"
SERVING_READY = "vllm-restore-ready"


def serving_pod(
    name,
    namespace,
    *,
    role,
    model_path=None,
    engine_args=None,
    checkpoint=False,
    restore_from=None,
    image=IMAGE,
    script="app.py",
    env_extra=None,
    cpu="8",
    memory="48Gi",
    node_name=None,
):
    """A one-GPU pod running k8s/serving_app.py from the serving-app ConfigMap.

    restore_from names a PodSnapshot: the pod then carries the restore
    annotation and no arguments, because the engine comes from the snapshot.
    checkpoint parks a freshly started engine for capture instead of serving.
    script picks another program from the same ConfigMap (the rollout borrower).
    node_name creates the pod already bound to that node, so the scheduler is
    not asked; the kubelet admits it and assigns the GPU.
    """
    if restore_from and (checkpoint or model_path):
        raise ValueError("a restored pod takes its model and mode from the snapshot")
    if not restore_from and not model_path:
        raise ValueError("model_path is required unless restoring")
    env = [{"name": "HF_HUB_OFFLINE", "value": "1"}, {"name": "SNAPSHOT_CONTROL_DIR", "value": "/snapshot-control"}]
    env += [{"name": k, "value": str(v)} for k, v in (env_extra or {}).items()]
    container = {
        "name": "main",
        "image": image,
        "imagePullPolicy": "IfNotPresent",
        "command": ["python3", f"/snapshot-app/{script}"],
        "env": env,
        "ports": [{"name": "api", "containerPort": 8000}],
        "resources": {"limits": {"nvidia.com/gpu": "1"}, "requests": {"cpu": cpu, "memory": memory}},
        "readinessProbe": {
            "exec": {"command": ["cat", f"/snapshot-control/{READY_FOR_SNAPSHOT if checkpoint else SERVING_READY}"]},
            "periodSeconds": 1,
            "failureThreshold": 1800,
        },
        "volumeMounts": [
            {"name": "model-cache", "mountPath": "/hf-cache"},
            {"name": "snapshot-control", "mountPath": "/snapshot-control", "subPath": "main"},
            {"name": "shm", "mountPath": "/dev/shm"},
            {"name": "app", "mountPath": "/snapshot-app", "readOnly": True},
        ],
    }
    metadata = {"name": name, "namespace": namespace, "labels": {"app": "gpu-lending", "role": role}}
    if restore_from:
        metadata["annotations"] = {RESTORE_ANNOTATION: restore_from}
    else:
        container["args"] = [json.dumps({"model": model_path, **(engine_args or {})})]
        if checkpoint:
            env.append({"name": "LENDING_CHECKPOINT", "value": "1"})
    pinned = {"nodeName": node_name} if node_name else {}
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": metadata,
        "spec": {
            **pinned,
            "restartPolicy": "Never",
            "terminationGracePeriodSeconds": 1,
            "runtimeClassName": "nvidia",
            "securityContext": {
                "seccompProfile": {"type": "Localhost", "localhostProfile": "profiles/block-iouring.json"}
            },
            "nodeSelector": {"nvidia.com/gpu.present": "true"},
            "containers": [container],
            "volumes": [
                {"name": "model-cache", "persistentVolumeClaim": {"claimName": "model-cache"}},
                {"name": "snapshot-control", "emptyDir": {}},
                {"name": "shm", "emptyDir": {"medium": "Memory", "sizeLimit": "1Gi"}},
                {"name": "app", "configMap": {"name": "serving-app"}},
            ],
        },
    }


def pod_snapshot(name, namespace, source_pod):
    return {
        "apiVersion": "nvidia.com/v1alpha1",
        "kind": "PodSnapshot",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {"source": {"podRef": {"name": source_pod, "containers": ["main"]}}},
    }
