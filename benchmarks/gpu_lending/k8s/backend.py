# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recall back ends on Kubernetes: cold start and Snapshot restore.

Both lend the same way and differ only in the serving pod created on recall.
The handoff is sequenced: the borrower is deleted by UID and seen gone before
the serving pod is created, so the pool never asks for more GPUs than it holds.
"""

import time

from ..cycle.machine import StepTimeout
from . import pods

COLD_START, SNAPSHOT_RESTORE = "cold_start", "snapshot_restore"


class KubeBackend:
    """One replica slot. gateway routes and judges serving traffic:
    remove(name), wait_drained(name, deadline), add(name, ip),
    first_token(ip, deadline), recall_endpoint(name, deadline) -> monotonic ns.
    rollouts reads the borrower's ledger: first_token(lease, deadline) and
    work(lease) -> BorrowerWork.
    """

    def __init__(
        self, kube, gateway, rollouts, *, slot, mechanism, serving, borrower, poll_s=0.25, clock=time
    ):
        if mechanism not in (COLD_START, SNAPSHOT_RESTORE):
            raise ValueError(f"unknown mechanism {mechanism}")
        if (mechanism == SNAPSHOT_RESTORE) != bool(serving.get("restore_from")):
            raise ValueError("snapshot_restore needs restore_from; cold_start must not have it")
        self.kube, self.gateway, self.rollouts = kube, gateway, rollouts
        self.slot, self.mechanism, self.serving, self.borrower = slot, mechanism, serving, borrower
        self.poll_s, self.clock = poll_s, clock
        self.generation = 0
        self.serving_name = self.serving_uid = self.borrower_name = self.borrower_uid = None
        self.uids = {}

    def adopt(self, serving_name):
        """Take over an already running serving pod as this slot's replica."""
        pod = self.kube.pod(serving_name)
        if pod is None:
            raise RuntimeError(f"no pod {serving_name} to adopt")
        self.serving_name, self.serving_uid = serving_name, pod["metadata"]["uid"]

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

    # Lend
    def drain_serving(self, deadline):
        self.gateway.remove(self.serving_name)
        self.gateway.wait_drained(self.serving_name, deadline)

    def release_serving(self, deadline):
        self.kube.delete_pod(self.serving_name, self.serving_uid)
        self._until(lambda: self.kube.pod(self.serving_name) is None, deadline, "serving pod removal")
        self.serving_name = self.serving_uid = None

    def start_borrower(self, deadline):
        self.generation += 1
        name = f"{self.slot}-borrow-{self.generation}"
        self.borrower_uid = self._start(name, self.borrower, "borrower")
        self.borrower_name = name  # set only once the UID is known
        self._until(lambda: self.kube.is_ready(self.borrower_name), deadline, "borrower readiness")

    def borrower_first_token(self, deadline):
        self.rollouts.first_token(self.borrower_name, deadline)

    # Recall
    def stop_borrower(self, deadline):
        self.kube.delete_pod(self.borrower_name, self.borrower_uid)
        return self.rollouts.work(self.borrower_name)

    def wait_device_released(self, deadline):
        self._until(lambda: self.kube.pod(self.borrower_name) is None, deadline, "borrower pod removal")
        self.borrower_name = self.borrower_uid = None

    def start_serving(self, deadline):
        name = f"{self.slot}-serve-{self.generation}"
        self.serving_uid = self._start(name, self.serving, "serving")
        self.serving_name = name

    def wait_engine_ready(self, deadline):
        self._until(lambda: self.kube.is_ready(self.serving_name), deadline, "serving readiness")

    def first_token(self, deadline):
        ip = self.kube.pod(self.serving_name)["status"]["podIP"]
        self.gateway.first_token(ip, deadline)
        self.gateway.add(self.serving_name, ip)

    def wait_recall_endpoint(self, deadline):
        return self.gateway.recall_endpoint(self.serving_name, deadline)

    def identity(self):
        return dict(self.uids)

    def cleanup(self):
        """Never leave a borrower holding the GPU after a failed cycle."""
        if self.borrower_name:
            self.kube.delete_pod(self.borrower_name, self.borrower_uid)
            self.borrower_name = self.borrower_uid = None
