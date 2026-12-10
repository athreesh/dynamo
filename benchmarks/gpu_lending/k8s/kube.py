# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Thin kubectl wrapper: always an explicit kubeconfig and namespace."""

import datetime
import json
import subprocess

PHASE_PREFIX = "LEND_PHASE "
RESTORE_SUMMARY = "Restore timing summary"


def _seconds(stamp):
    return datetime.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def pod_timeline(pod):
    """Seconds from pod creation to each true condition and to container start."""
    created = _seconds(pod["metadata"]["creationTimestamp"])
    status = pod.get("status", {})
    out = {
        c["type"]: _seconds(c["lastTransitionTime"]) - created
        for c in status.get("conditions", [])
        if c["status"] == "True"
    }
    for container in status.get("containerStatuses", []):
        started = container.get("state", {}).get("running", {}).get("startedAt")
        if started:
            out["ContainerStarted"] = _seconds(started) - created
    return out


def phase_events(log_text):
    """Phase records the serving app printed, in order."""
    return [
        json.loads(line.split(PHASE_PREFIX, 1)[1]) for line in log_text.splitlines() if PHASE_PREFIX in line
    ]


def restore_summary(agent_log, namespace, pod):
    """The agent's phase durations (Go duration strings) for one restored pod."""
    found = None
    for line in agent_log.splitlines():
        if RESTORE_SUMMARY in line and "{" in line:
            record = json.loads(line[line.index("{") :])
            if record.get("pod") == f"{namespace}/{pod}":
                found = record["restore"]
    return found


class Kube:
    def __init__(self, kubeconfig, namespace, run=subprocess.run):
        self.kubeconfig, self.namespace, self._run = kubeconfig, namespace, run

    def kubectl(self, *args, stdin=None, namespace=None, check=True):
        command = ["kubectl", "--kubeconfig", self.kubeconfig, "-n", namespace or self.namespace, *args]
        done = self._run(command, input=stdin, capture_output=True, text=True)
        if check and done.returncode != 0:
            raise RuntimeError(f"kubectl {' '.join(args)} failed: {done.stderr.strip()}")
        return done.stdout

    def apply(self, manifest):
        """Apply a manifest and return the object the API server stored."""
        return json.loads(self.kubectl("apply", "-f", "-", "-o", "json", stdin=json.dumps(manifest)))

    def create(self, manifest):
        """Create an object that must not exist yet and return its UID.

        The UID comes from the create response itself, so the caller never
        holds a name without the UID needed to delete it safely.
        """
        out = self.kubectl("create", "-f", "-", "-o", "json", stdin=json.dumps(manifest))
        return json.loads(out)["metadata"]["uid"]

    def pod(self, name):
        """The pod as a dict, or None when it does not exist."""
        out = self.kubectl("get", "pod", name, "-o", "json", "--ignore-not-found")
        return json.loads(out) if out.strip() else None

    def is_ready(self, name):
        pod = self.pod(name)
        if pod is None:
            return False
        if pod.get("status", {}).get("phase") == "Failed":
            raise RuntimeError(f"pod {name} failed")
        return any(
            c["type"] == "Ready" and c["status"] == "True" for c in pod.get("status", {}).get("conditions", [])
        )

    def delete_pod(self, name, uid):
        """Delete a pod only if it is still the one we started.

        The UID travels as a delete precondition, so the API server refuses
        the request when a same-name replacement has taken the pod's place.
        Returns False when no pod of that name exists. A delete without a
        UID would be unconditional, so it is refused before any request.
        """
        if not uid or not isinstance(uid, str):
            raise ValueError(f"refusing to delete pod {name} without its UID")
        options = {"kind": "DeleteOptions", "apiVersion": "v1", "preconditions": {"uid": uid}}
        path = f"/api/v1/namespaces/{self.namespace}/pods/{name}"
        try:
            self.kubectl("delete", "--raw", path, "-f", "-", stdin=json.dumps(options))
        except RuntimeError as error:
            if "NotFound" in str(error):
                return False
            raise
        return True

    def logs(self, name, container="main", namespace=None):
        return self.kubectl("logs", name, "-c", container, namespace=namespace)

    def gpu_uuid(self, name):
        out = self.kubectl("exec", name, "--", "nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader")
        return out.strip()
