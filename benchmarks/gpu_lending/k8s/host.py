# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side evidence that a stopped pod has really given its GPU back.

The run's pods live in a virtual cluster, so a pod vanishing there does not
prove the node released the device. Two independent observations do:
the host pod that carried the virtual pod's UID is gone (the kubelet has
finished with it), and NVML shows no compute process on the GPU.
"""

import json

VIRTUAL_UID = "vcluster.loft.sh/uid"
APPS_QUERY = ("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader")


class HostObserver:
    def __init__(self, host_kube, nvml_kube, nvml_pod, nvml_container):
        """host_kube reads the host namespace; nvml_kube can exec in a pod on
        the node that sees every GPU (the Snapshot agent)."""
        self.host_kube, self.nvml_kube = host_kube, nvml_kube
        self.nvml_pod, self.nvml_container = nvml_pod, nvml_container

    def host_pod_gone(self, virtual_uid):
        items = json.loads(self.host_kube.kubectl("get", "pods", "-o", "json"))["items"]
        return not any(p["metadata"].get("annotations", {}).get(VIRTUAL_UID) == virtual_uid for p in items)

    def gpu_idle(self, gpu_uuid):
        out = self.nvml_kube.kubectl("exec", self.nvml_pod, "-c", self.nvml_container, "--", *APPS_QUERY)
        return not any(line.split(",")[0].strip() == gpu_uuid for line in out.splitlines())
