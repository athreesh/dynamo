"""Publish free GPUs per host node for Candidate preflight inside the vcluster.

The operator in the vcluster sees only its own pods, so it cannot tell which GPUs other tenants
hold. This runs on the host, where it can list every pod, and writes ConfigMap
dgdr-gpu-availability (key nodes.json: {"updated", "nodes": [{name, labels, allocatable, free, unschedulable,
taints}]})
every 30 s. vcluster-values.yaml syncs it to dynamo-system/dgdr-gpu-availability.
"""

import datetime
import json
import os
import time

from kubernetes import client, config

GPU = "nvidia.com/gpu"
NAME = "dgdr-gpu-availability"


def container_gpus(container):
    # Requests if set, else limits: what the scheduler reserves for an extended resource.
    resources = container.resources
    for source in (resources.requests, resources.limits) if resources else ():
        if source and GPU in source:
            return int(source[GPU])
    return 0


def pod_gpus(pod):
    summed = sum(container_gpus(c) for c in pod.spec.containers or [])
    init = max((container_gpus(c) for c in pod.spec.init_containers or []), default=0)
    return max(summed, init)


def report(core):
    used = {}
    pods = core.list_pod_for_all_namespaces(
        field_selector="status.phase!=Succeeded,status.phase!=Failed"
    )
    for pod in pods.items:
        if pod.spec.node_name:
            used[pod.spec.node_name] = used.get(pod.spec.node_name, 0) + pod_gpus(pod)
    nodes = []
    for node in core.list_node().items:
        allocatable = int((node.status.allocatable or {}).get(GPU, "0"))
        if allocatable > 0:
            nodes.append(
                {
                    "name": node.metadata.name,
                    "labels": node.metadata.labels or {},
                    "allocatable": allocatable,
                    "free": max(0, allocatable - used.get(node.metadata.name, 0)),
                    "unschedulable": bool(node.spec.unschedulable),
                    "taints": [
                        {"key": t.key, "value": t.value, "effect": t.effect}
                        for t in node.spec.taints or []
                    ],
                }
            )
    now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
    return {"updated": now.isoformat().replace("+00:00", "Z"), "nodes": nodes}


def main():
    config.load_incluster_config()
    core = client.CoreV1Api()
    namespace = os.environ["NAMESPACE"]
    while True:
        try:
            body = client.V1ConfigMap(
                metadata=client.V1ObjectMeta(name=NAME),
                data={"nodes.json": json.dumps(report(core), sort_keys=True)},
            )
            # install.sh creates the ConfigMap; this account can only update it.
            core.replace_namespaced_config_map(NAME, namespace, body)
        # Keep reporting; downstream refuses a stale report.
        except Exception as error:
            print(f"report failed: {error}", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
