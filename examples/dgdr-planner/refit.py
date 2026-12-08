#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Re-fit a running deployment to its live traffic with DGDR.

A deployment whose frontend records request traces (cluster profile frontend section, e.g.
env/aws-dev-02/cluster-profile.yaml) can be re-fit in four steps:

  # 1. Cut the last 20 minutes of the DGD's traffic into a trace file on PVC my-traces.
  python3 refit.py cut my-model --minutes 20
  # 2. A search Request whose baseline is the running DGD, on that window.
  python3 refit.py request my-model search.yaml --window my-model-<end>.jsonl.gz \\
      --name my-model-refit [--planner planner.json] > refit.yaml
  kubectl create -f refit.yaml          # then wait for the Run; Candidates carry status.delta
  # 3. What would change: the live DGD against a proposed Candidate.
  python3 refit.py diff my-model <candidate>
  # 4. Apply only after a person approved that diff; fails if the DGD or Candidate changed since.
  python3 refit.py apply my-model <candidate> --approved refit-my-model-<candidate>-<generation>-<digest>.json

The cut uses the Planner image's window cutter (dynamo.planner.retune.live.window_cut) in a Pod
on the frontend's node (the trace claim may be ReadWriteOnce); a second Pod copies the window.
Needs kubectl (context from --context, namespace from --namespace, default dgdr) and PyYAML.
"""
import argparse
import difflib
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baseline_request import build  # noqa: E402

# Cut Pod: cut the window into /out (an emptyDir), then serve it to the load Pod.
_CUT = """
import http.server, os, sys
from dynamo.planner.retune.live.window_cut import cut_window_inprocess
start, end, name, dgd = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4]
root = "/trace/segments/" + dgd  # this DGD's frontends only (cluster profile path)
r = cut_window_inprocess(root, start, end, end, "/out/" + name, max_rows=2_000_000)
print(r, flush=True)
if r.path is None:
    sys.exit("empty window")
print("CUT_DONE", flush=True)
os.chdir("/out")
http.server.ThreadingHTTPServer(("", 8000), http.server.SimpleHTTPRequestHandler).serve_forever()
"""

# Load Pod: copy the served window onto my-traces (no partial file under the final name).
_LOAD = """
import os, sys, urllib.request
url, name = sys.argv[1], sys.argv[2]
urllib.request.urlretrieve(url, "/out/." + name)
os.replace("/out/." + name, "/out/" + name)
print(name, os.path.getsize("/out/" + name), "bytes")
"""


# kubectl with the approved context (--context); every call goes through it.
KUBECTL = ["kubectl"]


def rollback_cmd(a, path):
    """The create that restores PATH, on the same context and namespace as this run."""
    cmd = shlex.join([*KUBECTL, "-n", a.namespace, "create", "-f", path])
    kc = os.environ.get("KUBECONFIG")
    return f"KUBECONFIG={shlex.quote(kc)} {cmd}" if kc else cmd


def kubectl(ns, *args, input=None):
    result = subprocess.run(
        [*KUBECTL, "-n", ns, *args], input=input, capture_output=True, text=True
    )
    if result.returncode != 0:
        sys.exit(f"kubectl {' '.join(args)}: {result.stderr.strip()}")
    return result.stdout


def get(ns, kind, name):
    return json.loads(kubectl(ns, "get", kind, name, "-o", "json"))


def components(dgd):
    return {c["name"]: c for c in dgd["spec"]["components"]}


def of_type(dgd, kind):
    return [c for c in dgd["spec"]["components"] if c.get("type") == kind]


def pod(name, image, script, args, volumes, mounts, node=None):
    spec = {
        "restartPolicy": "Never",
        "securityContext": {"fsGroup": 65532},  # my-traces' group (AGENTS.md step 1)
        "containers": [
            {
                "name": "main",
                "image": image,
                "command": ["python3", "-c", script, *args],
                "volumeMounts": mounts,
            }
        ],
        "volumes": volumes,
    }
    if node:
        spec["nodeName"] = node
        spec["tolerations"] = [{"operator": "Exists"}]
    meta = {"name": name, "labels": {"app": "refit-cut"}}
    return {"apiVersion": "v1", "kind": "Pod", "metadata": meta, "spec": spec}


def wait_pod(ns, name, done):
    """Poll a Pod until done(phase, log) holds or it fails; returns its log."""
    for _ in range(180):
        phase = kubectl(ns, "get", "pod", name, "-o", "jsonpath={.status.phase}")
        started = phase in ("Running", "Succeeded", "Failed")
        log = kubectl(ns, "logs", name) if started else ""
        if phase == "Failed" or done(phase, log):
            return phase, log
        time.sleep(5)
    return "timed out", log


def cmd_cut(a):
    dgd = get(a.namespace, "dgd", a.dgd)
    frontends = of_type(dgd, "frontend")
    planners = of_type(dgd, "planner")
    if len(frontends) != 1:
        sys.exit("refit cut needs exactly one frontend component")
    pod_spec = frontends[0]["podTemplate"]["spec"]
    mounts = pod_spec["containers"][0].get("volumeMounts", [])
    trace = {m["name"] for m in mounts if m["mountPath"] == "/trace"}
    claims = [
        v["persistentVolumeClaim"]["claimName"]
        for v in pod_spec.get("volumes", [])
        if v["name"] in trace and "persistentVolumeClaim" in v
    ]
    if len(claims) != 1:
        sys.exit(
            "the frontend mounts no trace claim at /trace; is request-trace recording on?"
        )
    image = a.image or (
        planners and planners[0]["podTemplate"]["spec"]["containers"][0]["image"]
    )
    if not image:
        sys.exit("no Planner component to take the image from; pass --image")
    label = f"nvidia.com/dynamo-graph-deployment-name={a.dgd}"
    pods = json.loads(kubectl(a.namespace, "get", "pods", "-l", label, "-o", "json"))
    pods = pods["items"]
    nodes = {
        p["spec"].get("nodeName")
        for p in pods
        if any(
            v.get("persistentVolumeClaim", {}).get("claimName") == claims[0]
            for v in p["spec"].get("volumes", [])
        )
    }
    if len(nodes) != 1 or None in nodes:
        sys.exit(
            f"frontend Pods with the trace claim run on {sorted(map(str, nodes))}; need one node"
        )
    end_ms = int(a.end_ms or time.time() * 1000)
    start_ms = end_ms - int(a.minutes * 60_000)
    out = f"{a.dgd}-{end_ms}.jsonl.gz"
    # The trace claim may be ReadWriteOnce and in another zone than my-traces, so the cut
    # runs on the frontend's node and a second Pod, scheduled anywhere, copies the window
    # over the Pod network.
    cut, load = f"refit-cut-{end_ms}", f"refit-load-{end_ms}"
    trace = {"persistentVolumeClaim": {"claimName": claims[0], "readOnly": True}}
    cut_spec = pod(
        cut,
        image,
        _CUT,
        [str(start_ms), str(end_ms), out, a.dgd],
        [{"name": "trace", **trace}, {"name": "out", "emptyDir": {}}],
        [
            {"name": "trace", "mountPath": "/trace", "readOnly": True},
            {"name": "out", "mountPath": "/out"},
        ],
        node=nodes.pop(),
    )
    kubectl(a.namespace, "create", "-f", "-", input=json.dumps(cut_spec))
    try:
        phase, log = wait_pod(a.namespace, cut, lambda p, l: "CUT_DONE" in l)
        if "CUT_DONE" not in log:
            sys.exit(f"window cut {phase}:\n{log}")
        print(log.strip(), file=sys.stderr)
        ip = kubectl(a.namespace, "get", "pod", cut, "-o", "jsonpath={.status.podIP}")
        load_spec = pod(
            load,
            image,
            _LOAD,
            [f"http://{ip}:8000/{out}", out],
            [{"name": "out", "persistentVolumeClaim": {"claimName": "my-traces"}}],
            [{"name": "out", "mountPath": "/out"}],
        )
        kubectl(a.namespace, "create", "-f", "-", input=json.dumps(load_spec))
        phase, log = wait_pod(a.namespace, load, lambda p, l: p == "Succeeded")
        if phase != "Succeeded":
            sys.exit(f"copy to my-traces {phase}:\n{log}")
        print(log.strip(), file=sys.stderr)
    finally:
        gone = ["--ignore-not-found", "--wait=false"]
        kubectl(a.namespace, "delete", "pod", cut, load, *gone)
    print(out)


# Fields each Candidate derives (planner.py planner_config) or the cluster profile owns.
_DERIVED = {"environment", "mode", "backend", "model_name", "ais_perf_model"}
_DERIVED |= {"scale_up_lead_seconds"}


def live_planner(dgd):
    """The running Planner's inline --config, so every Candidate keeps its autoscaling."""
    for c in of_type(dgd, "planner"):
        args = c["podTemplate"]["spec"]["containers"][0].get("args", [])
        value = args[args.index("--config") + 1] if "--config" in args[:-1] else ""
        try:
            config = json.loads(value)
        except ValueError:
            sys.exit(
                "the running Planner's --config is not inline JSON; pass --planner"
            )
        return {k: v for k, v in config.items() if k not in _DERIVED}
    return None


def cmd_request(a):
    dgd = get(a.namespace, "dgd", a.dgd)
    with open(a.search) as f:
        search = yaml.safe_load(f)
    workload = search["spec"].setdefault("workload", {})
    workload["trace"] = {
        "format": workload.get("trace", {}).get("format", "Dynamo"),
        "source": {
            "persistentVolumeClaim": {"claimName": "my-traces", "subPath": a.window}
        },
    }
    baseline = {
        "apiVersion": dgd["apiVersion"],
        "kind": dgd["kind"],
        "spec": dgd["spec"],
    }
    planner = (
        None  # an explicit --planner, then the search's spec.planner, then the live one
    )
    if a.planner:
        with open(a.planner) as f:
            planner = json.load(f)
    elif "planner" not in search["spec"]:
        planner = live_planner(dgd)
    request = build(search, baseline, a.name, a.dgd, a.rope_theta, planner)
    request["metadata"]["namespace"] = a.namespace  # the DGD's, not the search file's
    yaml.safe_dump(request, sys.stdout, sort_keys=False)


def digest(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


def valid_candidate(ns, name):
    """A Candidate whose spec is the full proposal: Valid=True. Otherwise (e.g. OverrideFailed)
    its spec can lack the Request's overrides."""
    cand = get(ns, "dgdc", name)
    conditions = cand.get("status", {}).get("conditions", [])
    if not any(
        c.get("type") == "Valid" and c.get("status") == "True" for c in conditions
    ):
        sys.exit(f"dgdc/{name} is not Valid=True; it cannot be proposed")
    return cand


def cmd_diff(a):
    dgd = get(a.namespace, "dgd", a.dgd)
    cand = valid_candidate(a.namespace, a.candidate)
    live, proposed = dgd["spec"], cand["spec"]
    left = yaml.safe_dump(live, sort_keys=True).splitlines(keepends=True)
    right = yaml.safe_dump(proposed, sort_keys=True).splitlines(keepends=True)
    sys.stdout.writelines(
        difflib.unified_diff(left, right, f"dgd/{a.dgd}", f"dgdc/{a.candidate}")
    )
    for name, c in components(cand).items():
        old = components(dgd).get(name, {})
        if c.get("replicas") != old.get("replicas"):
            print(
                f"# {name}: replicas {old.get('replicas')} -> {c.get('replicas')}",
                file=sys.stderr,
            )
    # What was reviewed: apply refuses anything else, so a live change after this diff
    # (a Planner scale-up, a hand edit) needs a new diff and a new approval.
    record = {
        "dgd": a.dgd,
        "uid": dgd["metadata"]["uid"],
        "generation": dgd["metadata"]["generation"],
        "candidate": a.candidate,
        "candidateDigest": digest(proposed),
    }
    # One record per reviewed state, never overwritten: an older approval keeps naming
    # the state it approved, and a later diff cannot revive it.
    tag = f"g{record['generation']}-{record['candidateDigest'][:12]}"
    path = a.record or f"refit-{a.dgd}-{a.candidate}-{tag}.json"
    try:
        with open(path, "x") as f:
            json.dump(record, f, indent=1)
    except FileExistsError:
        with open(path) as f:
            if json.load(f) != record:
                sys.exit(
                    f"{path} exists for another state; diff never rewrites a record"
                )
    print(
        f"# reviewed state saved to {path}; apply with --approved {path}",
        file=sys.stderr,
    )


def cmd_apply(a):
    with open(a.approved) as f:
        record = json.load(f)
    if (record["dgd"], record["candidate"]) != (a.dgd, a.candidate):
        sys.exit(
            f"{a.approved} approves dgdc/{record['candidate']} for dgd/{record['dgd']}"
        )
    proposed = valid_candidate(a.namespace, a.candidate)["spec"]
    if digest(proposed) != record["candidateDigest"]:
        sys.exit(f"dgdc/{a.candidate} changed since the diff; run diff again")
    saved = a.approved + ".previous.json"  # written by recreate before it deletes
    gone = not kubectl(
        a.namespace, "get", "dgd", a.dgd, "--ignore-not-found", "-o", "name"
    )
    if a.recreate and gone and os.path.exists(saved):  # a definite create failure
        with open(saved) as f:
            return create(a, json.load(f), proposed, saved)
    for spent, check in (
        (saved + ".unresolved", "nothing was created"),
        (saved + ".tmp", "the delete happened"),
    ):  # an earlier run whose outcome is unknown
        if gone and os.path.exists(spent):
            sys.exit(
                f"dgd/{a.dgd} is absent and an earlier apply ended with an unknown outcome; "
                f"this approval does not create again. The old spec is in {spent}: roll back "
                f"with {rollback_cmd(a, spent)}, or once you have confirmed {check}, "
                f"rename it to {saved} and rerun apply --recreate"
            )
    # One write: the tests fail it if the DGD was replaced or its spec changed since the
    # diff. A JSON patch, not a merge patch, so spec fields the Candidate leaves out go too.
    patch = [
        {"op": "test", "path": "/metadata/uid", "value": record["uid"]},
        {"op": "test", "path": "/metadata/generation", "value": record["generation"]},
        {"op": "replace", "path": "/spec", "value": proposed},
    ]
    result = subprocess.run(
        [
            *KUBECTL,
            "-n",
            a.namespace,
            "patch",
            "dgd",
            a.dgd,
            "--type",
            "json",
            "-p",
            json.dumps(patch),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0 and "topology is immutable" in result.stderr:
        if not a.recreate:
            sys.exit(
                f"dgd/{a.dgd} cannot change its components in place; rerun with "
                "--recreate to delete and re-create it (it stops serving meanwhile)"
            )
        return recreate(a, record, proposed)
    elif result.returncode != 0:
        sys.exit(
            f"not applied: dgd/{a.dgd} changed since the diff or the patch failed; "
            f"run diff again ({result.stderr.strip()})"
        )
    print(f"dgd/{a.dgd} now has the spec of dgdc/{a.candidate}")


_REJECTED = ("Forbidden", "Invalid", "BadRequest")
_OPERATOR_OWNED = {
    "kubectl.kubernetes.io/last-applied-configuration",
    "nvidia.com/current-worker-hash",
    "nvidia.com/current-worker-hash-v2",
    "nvidia.com/dynamo-operator-origin-version",
    "nvidia.com/workload-provider",
}


def exists(a):
    """True or False when the API answers, None when it does not."""
    result = subprocess.run(
        [
            *KUBECTL,
            "-n",
            a.namespace,
            "get",
            "dgd",
            a.dgd,
            "--ignore-not-found",
            "-o",
            "name",
        ],
        capture_output=True,
        text=True,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else None


def recreate(a, record, proposed):
    """Delete the DGD only as reviewed (uid and generation, fenced by a delete precondition
    on uid and resourceVersion), wait until its Pods are gone, then create it again under its
    name with the new spec. The old object is saved first, so a failed create can be resumed
    (rerun apply --recreate) or rolled back (kubectl create -f <saved>)."""
    path = f"/apis/nvidia.com/v1beta1/namespaces/{a.namespace}/dynamographdeployments/{a.dgd}"
    saved = a.approved + ".previous.json"
    for _ in range(5):
        live = get(a.namespace, "dgd", a.dgd)
        meta = live["metadata"]
        if (meta["uid"], meta["generation"]) != (record["uid"], record["generation"]):
            sys.exit(f"not applied: dgd/{a.dgd} changed since the diff; run diff again")
        keep = {k: meta[k] for k in ("name", "namespace", "labels") if k in meta}
        # Annotations carry user choices outside the spec (e.g. the Grove opt-out); the ones
        # the operator stamps at creation or rollout belong to the old object.
        notes = {
            k: v
            for k, v in (meta.get("annotations") or {}).items()
            if k not in _OPERATOR_OWNED
        }
        if notes:
            keep["annotations"] = notes
        old = {"apiVersion": live["apiVersion"], "kind": live["kind"], "metadata": keep}
        with open(
            saved + ".tmp", "w"
        ) as f:  # resumable only once the delete is accepted
            json.dump({**old, "spec": live["spec"]}, f, indent=1)
        pre = {"uid": meta["uid"], "resourceVersion": meta["resourceVersion"]}
        # Foreground: the DGD stays until the objects it owns (down to the Pods) are gone.
        options = {"kind": "DeleteOptions", "apiVersion": "v1", "preconditions": pre}
        options["propagationPolicy"] = "Foreground"
        result = subprocess.run(
            [*KUBECTL, "delete", "--raw", path, "-f", "-"],
            input=json.dumps(options),
            capture_output=True,
            text=True,
        )
        if result.returncode == 0:
            os.replace(saved + ".tmp", saved)
            break
        # A definite answer (refused, already gone, precondition failed) deleted nothing
        # under this approval: no backup may remain to resume or promote.
        definite = _REJECTED + ("NotFound", "Conflict")
        if any(f"Error from server ({r})" in result.stderr for r in definite):
            os.remove(saved + ".tmp")
            if "Error from server (Conflict)" in result.stderr:
                continue  # the status changed since the read: re-read and re-check
            sys.exit(f"not applied: delete refused ({result.stderr.strip()})")
        # No definite answer: the delete may have happened.
        found = exists(a)
        state = {True: "still exists", False: "is now absent"}.get(
            found, "is in an unknown state"
        )
        sys.exit(
            f"delete reported an error ({result.stderr.strip()}); dgd/{a.dgd} {state}."
            f" Its last spec is in {saved}.tmp. If you confirm the delete happened, "
            f"rename it to {saved} and rerun apply --recreate, or roll back with "
            f"{rollback_cmd(a, saved + '.tmp')}"
        )
    else:
        sys.exit(f"not applied: dgd/{a.dgd} kept changing; run diff again")
    create(a, old, proposed, saved)


def create(a, old, proposed, saved):
    # The old Pods must release their GPUs and the trace claim before the new ones start.
    kubectl(a.namespace, "wait", "--for=delete", f"dgd/{a.dgd}", "--timeout=10m")
    label = f"nvidia.com/dynamo-graph-deployment-name={a.dgd}"
    for _ in range(120):  # re-list: a Pod an old controller starts late is seen too
        if not kubectl(a.namespace, "get", "pod", "-l", label, "-o", "name"):
            break
        time.sleep(5)
    else:
        sys.exit(
            f"dgd/{a.dgd}'s Pods are still there after 10 min; rerun apply --recreate"
        )
    new = json.dumps({**old, "spec": proposed})
    # Spent before the create is sent: an interrupt or crash after it may commit leaves
    # nothing resumable. Restored below only after a definite rejection.
    unresolved = saved + ".unresolved"
    os.replace(saved, unresolved)
    result = subprocess.run(
        [*KUBECTL, "-n", a.namespace, "create", "-f", "-"],
        input=new,
        capture_output=True,
        text=True,
    )
    # Only reasons that mean the API refused the object; Timeout, InternalError and
    # ServiceUnavailable can still commit.
    rejected = any(f"Error from server ({r})" in result.stderr for r in _REJECTED)
    if result.returncode != 0 and not (rejected and exists(a) is False):
        # A transport error or timeout may still commit, and a visible or unreadable DGD
        # may be this create: never resumable again from this record.
        sys.exit(
            f"create reported an error ({result.stderr.strip()}); dgd/{a.dgd} may exist or "
            f"still be created, so this approval is spent; check it by hand. The old spec is in {unresolved}"
        )
    if result.returncode != 0:
        os.replace(unresolved, saved)
        sys.exit(
            f"dgd/{a.dgd} was deleted but the new one was not created "
            f"({result.stderr.strip()}). Rerun apply --recreate to retry, or roll back "
            f"with {rollback_cmd(a, saved)}"
        )
    os.replace(unresolved, a.approved + ".applied")  # done: cannot resume again
    print(f"dgd/{a.dgd} now has the spec of dgdc/{a.candidate}")


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--namespace", "-n", default="dgdr")
    p.add_argument(
        "--context", help="kube context for every kubectl call (default: current)"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser(
        "cut", help="cut a window of the DGD's recorded traffic onto PVC my-traces"
    )
    c.add_argument("dgd")
    c.add_argument("--minutes", type=float, default=20)
    c.add_argument("--end-ms", type=int, help="window end, Unix ms (default now)")
    c.add_argument(
        "--image", help="image with dynamo.planner (default: the DGD's Planner image)"
    )
    r = sub.add_parser(
        "request", help="a search Request whose baseline is the running DGD"
    )
    r.add_argument("dgd")
    r.add_argument("search")
    r.add_argument("--window", required=True, help="file on PVC my-traces (from cut)")
    r.add_argument("--name", required=True)
    r.add_argument("--rope-theta", type=float)
    r.add_argument(
        "--planner", help="JSON PlannerConfig fields (default: the running Planner's)"
    )
    d = sub.add_parser("diff", help="the running DGD against a proposed Candidate")
    d.add_argument("dgd")
    d.add_argument("candidate")
    d.add_argument(
        "--record",
        help="file for the reviewed state (default: named by generation and digest)",
    )
    ap = sub.add_parser(
        "apply", help="give the DGD a Candidate's spec (after approval)"
    )
    ap.add_argument("dgd")
    ap.add_argument("candidate")
    ap.add_argument("--approved", required=True, help="diff's record, once approved")
    ap.add_argument(
        "--recreate", action="store_true", help="allow delete + create (an outage)"
    )
    a = p.parse_args(argv)
    if not a.context:  # pin the current one, so every call and rollback names it
        a.context = subprocess.run(
            ["kubectl", "config", "current-context"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    KUBECTL[1:] = ["--context", a.context]
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
