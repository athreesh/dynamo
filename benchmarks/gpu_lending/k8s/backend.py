# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recall back ends on Kubernetes: cold start and Snapshot restore.

Both lend the same way and differ only in the serving pod created on recall.
The handoff is sequenced: the borrower is deleted by UID and seen gone before
the serving pod is created, so the pool never asks for more GPUs than it holds.
"""

import time
import uuid

from ..cycle.machine import StepTimeout
from . import pods

COLD_START, SNAPSHOT_RESTORE = "cold_start", "snapshot_restore"


class KubeBackend:
    """One replica slot. gateway routes and judges serving traffic:
    remove(name), wait_drained(name, deadline), add(name, ip),
    first_token(ip, deadline), recall_endpoint(name, deadline) -> monotonic ns.
    rollouts reads the borrower's ledger: first_token(lease, deadline, stop) and
    work(lease) -> BorrowerWork. host confirms device release on the node:
    host_pod_gone(virtual_uid) and gpu_idle(gpu_uuid).
    """

    def __init__(
        self, kube, gateway, rollouts, host, *, slot, mechanism, serving, borrower, run_id=None, poll_s=0.25,
        clock=time,
    ):  # fmt: skip
        if mechanism not in (COLD_START, SNAPSHOT_RESTORE):
            raise ValueError(f"unknown mechanism {mechanism}")
        if (mechanism == SNAPSHOT_RESTORE) != bool(serving.get("restore_from")):
            raise ValueError("snapshot_restore needs restore_from; cold_start must not have it")
        self.kube, self.gateway, self.rollouts, self.host = kube, gateway, rollouts, host
        # Pod names carry a token unique to this back end, so a pod, and the
        # borrower ledger named after it, is never reused by a later run.
        self.slot = f"{slot}-{uuid.uuid4().hex[:6] if run_id is None else run_id}"
        self.mechanism, self.serving, self.borrower = mechanism, serving, borrower
        self.poll_s, self.clock = poll_s, clock
        self.generation = 0
        self.serving_name = self.serving_uid = self.borrower_name = self.borrower_uid = None
        self.serving_gpu = self.borrower_gpu = None
        self.uids, self.observed, self.exited_lease, self.unreleased = {}, {}, None, None

    def adopt(self, serving_name):
        """Take over an already running serving pod as this slot's replica."""
        pod = self.kube.pod(serving_name)
        if pod is None:
            raise RuntimeError(f"no pod {serving_name} to adopt")
        self.serving_name, self.serving_uid = serving_name, pod["metadata"]["uid"]
        self.serving_gpu = self.kube.gpu_uuid(serving_name)
        self.observed["serving_gpu_before"] = self.serving_gpu

    def _until(self, condition, deadline, what):
        while not condition():
            if self.clock.monotonic() >= deadline:
                raise StepTimeout(f"{what} not reached by the deadline")
            self.clock.sleep(self.poll_s)

    def _start(self, name, spec, role):
        """Create a pod and return its UID from the create response."""
        uid = self.kube.create(pods.serving_pod(name, self.kube.namespace, role=role, **spec))
        self.uids[name] = uid
        return uid

    def _released(self, role, name, uid, gpu, deadline):
        """Block until the node has released the GPU, recording each observation.

        Three separate facts, each stamped when first seen: the virtual pod is
        gone, the host pod for that UID is gone (kubelet), and NVML shows no
        process on the GPU. Only then may the next pod be created.

        A pod whose GPU was never learned is refused, unless the host showed
        it unbound just before its delete: a pod that never reached the node
        held no device, and the missing third fact is recorded as such.
        """
        checks = [
            ("virtual_pod_gone", lambda: self.kube.pod(name) is None),
            ("kubelet_released", lambda: self.host.host_pod_gone(uid)),
            ("nvml_released", lambda: self.host.gpu_idle(gpu)),
        ]
        if gpu is None:
            if self.observed.get("borrower_never_bound") != name:
                raise RuntimeError(f"{role} {name}: GPU unknown, so its release cannot be confirmed")
            checks.pop()
            self.observed[f"{role}_nvml_unobserved"] = name
        for label, check in checks:
            self._until(check, deadline, f"{role} {label}")
            self.observed[f"{role}_{label}_ns"] = str(self.clock.monotonic_ns())

    # Lend
    def drain_serving(self, deadline):
        # A cycle's evidence starts here, so one slot's cycles do not mix.
        self.uids = {self.serving_name: self.serving_uid}
        self.observed = {"serving_gpu_before": self.serving_gpu}
        self.gateway.remove(self.serving_name)
        self.gateway.wait_drained(self.serving_name, deadline)

    def release_serving(self, deadline):
        self.kube.delete_pod(self.serving_name, self.serving_uid)
        self._released("serving", self.serving_name, self.serving_uid, self.serving_gpu, deadline)
        self.serving_name = self.serving_uid = self.serving_gpu = None

    def start_borrower(self, deadline):
        self.generation += 1
        name = f"{self.slot}-borrow-{self.generation}"
        self.borrower_uid = self._start(name, self.borrower, "borrower")
        self.borrower_name = name  # set only once the UID is known
        self._until(lambda: self.interrupted() or self.kube.is_ready(name), deadline, "borrower readiness")
        if self.kube.is_ready(name):  # a recall can end the wait first: that borrower's GPU is never learned
            self.borrower_gpu = self.kube.gpu_uuid(name)
            self.observed["borrower_gpu"] = self.borrower_gpu

    def _identify_borrower(self, deadline=None):
        """Settle what a borrower that never got ready holds, right before its delete.

        Either the host shows it unbound (no node, so no device), or its
        container answers with the GPU it was given. With a deadline this is
        retried while the container is still coming up; without one it is a
        single attempt, and an unknown GPU is left for the release check to refuse.
        """
        while self.borrower_gpu is None:
            if not self.host.host_pod_bound(self.borrower_uid):
                self.observed["borrower_never_bound"] = self.borrower_name
                return
            try:
                self.borrower_gpu = self.kube.gpu_uuid(self.borrower_name) or None
            except RuntimeError:
                pass  # bound, container not up yet
            if self.borrower_gpu is not None:
                self.observed["borrower_gpu"] = self.borrower_gpu
            elif deadline is None or self.clock.monotonic() >= deadline:
                return
            else:
                self.clock.sleep(self.poll_s)

    interrupted = staticmethod(lambda: False)  # a caller may replace it: a recall ends both borrower waits

    def borrower_first_token(self, deadline):
        self.rollouts.first_token(self.borrower_name, deadline, self.interrupted)

    # Recall
    def stop_borrower(self, deadline):
        self._identify_borrower(deadline)
        self.kube.delete_pod(self.borrower_name, self.borrower_uid)

    def wait_device_released(self, deadline):
        self._released("borrower", self.borrower_name, self.borrower_uid, self.borrower_gpu, deadline)
        self.exited_lease = self.borrower_name
        self.borrower_name = self.borrower_uid = self.borrower_gpu = None

    def collect_work(self):
        """The last lease's work, read after the borrower exited (so a
        trajectory flushed while terminating counts) and after the recall
        steps (so the read cannot hold up the serving pod)."""
        lease, self.exited_lease = self.exited_lease, None
        return self.rollouts.work(lease) if lease else None

    def start_serving(self, deadline):
        name = f"{self.slot}-serve-{self.generation}"
        self.serving_uid = self._start(name, self.serving, "serving")
        self.serving_name = name

    def wait_engine_ready(self, deadline):
        self._until(lambda: self.kube.is_ready(self.serving_name), deadline, "serving readiness")
        self.serving_gpu = self.kube.gpu_uuid(self.serving_name)
        self.observed["serving_gpu_after"] = self.serving_gpu

    def first_token(self, deadline):
        ip = self.kube.pod(self.serving_name)["status"]["podIP"]
        self.gateway.first_token(ip, deadline)
        self.gateway.add(self.serving_name, ip)

    def wait_recall_endpoint(self, deadline):
        return self.gateway.recall_endpoint(self.serving_name, deadline)

    def identity(self):
        """Pod UIDs, GPU UUIDs and release observations seen during the cycle."""
        return {**self.uids, **self.observed}

    def cleanup(self):
        """Never leave a borrower holding the GPU after a failed cycle. The
        delete is sent here; its release is still unconfirmed, so the pod's
        identity is kept for confirm_released."""
        if self.borrower_name:
            self._identify_borrower()
            self.unreleased = (self.borrower_name, self.borrower_uid, self.borrower_gpu)  # kept even if the delete fails
            self.borrower_name = self.borrower_uid = self.borrower_gpu = None
            self.kube.delete_pod(*self.unreleased[:2])

    def confirm_released(self, deadline):
        """Block until a borrower deleted by cleanup has given its GPU back.
        Nothing may be created on the slot before this returns."""
        if self.unreleased:
            self._released("cleanup", *self.unreleased, deadline)
            self.unreleased = None
