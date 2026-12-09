#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Evaluation only: GPU-free coverage sweep of vLLM recipes through DGDR.

For every vLLM recipe (a file under recipes/ holding one DynamoGraphDeployment) and every GPU
type, build a search Request with baseline_request.py and run it on the cluster (AISimulate
runs on CPU). Each cell records the Request (or why none), the Run outcome, Candidates Valid and
Deployable, the recipe facts the Run kept (context length, RoPE) and the recipe's
quantization, which perf model the Candidates got (op-level or a fallback), and the best
Candidate's simulated goodput/GPU against the recipe's.

  python3 sweep.py plan  DIR --recipes ../../recipes --skus h100_sxm,b200_sxm
  python3 sweep.py run   DIR --search env/aws-dev-02/search-aws.yaml --concurrency 6
  python3 sweep.py matrix DIR          # DIR/MATRIX.md

`run` is idempotent: a cell with DIR/cells/<id>.json is done. Each Request is deleted once its
cell is recorded (Runs and Candidates are owned by it). kubectl uses $KUBECONFIG and $CTX.
"""
import argparse
import concurrent.futures as cf
import copy
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baseline_request  # noqa: E402

SKUS = (
    "h100_sxm,h200_sxm,b200_sxm,b300_sxm,gb200,gb300,a100_sxm,a100_pcie,"
    "h100_pcie,l40s,l4,a30,b60,rtx_pro_6000_server"
)
GPUS_PER_NODE = {"gb200": 4, "gb300": 4}
FACT_FLAGS = (
    "--model",
    "--served-model-name",
    "--max-model-len",
    "--quantization",
    "--hf-overrides",
    "--kv-cache-dtype",
    "--speculative-config",
)


def kubectl(*args, stdin=None, check=True):
    ctx = ["--context", os.environ["CTX"]] if os.environ.get("CTX") else []
    ns = ["-n", os.environ.get("NS", "dgdr")]
    r = subprocess.run(
        ["kubectl", *ctx, *ns, *args], input=stdin, capture_output=True, text=True
    )
    if check and r.returncode:
        raise RuntimeError(r.stderr.strip() or r.stdout.strip())
    return r


def main_container(component):
    """The worker container, found the way the operator finds it (shellargs.go)."""
    main = (component.get("extraPodSpec") or {}).get("mainContainer")
    if main:
        return main
    containers = ((component.get("podTemplate") or {}).get("spec") or {}).get(
        "containers"
    ) or []
    named = [c for c in containers if c.get("name") == "main"]
    return named[0] if named else (containers[0] if len(containers) == 1 else None)


def gpu_limit(component, container):
    for res in (component.get("resources"), (container or {}).get("resources")):
        for kind in ("limits", "requests"):
            vals = (res or {}).get(kind) or {}
            for key in ("gpu", "nvidia.com/gpu"):
                if vals.get(key):
                    return int(vals[key])
    return 0


def hf_id(model):
    """An HF id from a model reference; a hub cache path maps back to ORG/NAME."""
    if not model:
        return None
    m = re.search(r"models--([^/]+?)--([^/]+)", model)
    if m:
        return f"{m.group(1)}/{m.group(2)}"
    return None if model.startswith("/") or "$" in model else model


def recipe_facts(path):
    """Model, GPU count and engine flags read from a recipe's GPU workers. $(VAR) references
    are expanded from the container env here only to name the model; the operator sees the
    recipe as written."""
    with open(path) as f:
        docs = [d for d in yaml.safe_load_all(f) if d]
    dgds = [d for d in docs if d.get("kind") == "DynamoGraphDeployment"]
    if len(dgds) != 1:
        return {"error": f"{len(dgds)} DynamoGraphDeployments in the file"}
    spec = dgds[0].get("spec") or {}
    comps = spec.get("services") or spec.get("components") or {}
    if isinstance(comps, dict):
        comps = list(comps.values())
    facts = {"gpus": 0, "model": None, "flags": {}, "unexpanded": []}
    for comp in comps:
        main = main_container(comp)
        gpu = gpu_limit(comp, main)
        nodes = int((comp.get("multinode") or {}).get("nodeCount") or 1)
        facts["gpus"] += gpu * nodes * int(comp.get("replicas") or 1)
        if not gpu or not main:
            continue
        env = {
            e["name"]: str(e.get("value", ""))
            for e in main.get("env") or []
            if "name" in e
        }
        words = []
        for part in (main.get("command") or []) + (main.get("args") or []):
            try:
                words += shlex.split(str(part))
            except ValueError:
                words += str(part).split()
        for i, w in enumerate(words):
            if not w.startswith("--"):
                continue
            key, _, val = w.partition("=")
            if not val and i + 1 < len(words) and not words[i + 1].startswith("--"):
                val = words[i + 1]
            if key in FACT_FLAGS and key not in facts["flags"]:
                if "$" in val:
                    facts["unexpanded"].append(key)
                facts["flags"][key] = re.sub(
                    r"\$(?:\((\w+)\)|\{(\w+)\}|(\w+))",
                    lambda m: env.get(
                        m.group(1) or m.group(2) or m.group(3), m.group(0)
                    ),
                    val,
                )
    facts["model"] = hf_id(facts["flags"].get("--model")) or hf_id(
        facts["flags"].get("--served-model-name")
    )
    return facts


def plan(a):
    recipes = []
    for root, _, files in os.walk(a.recipes):
        for f in sorted(files):
            p = os.path.join(root, f)
            # kustomize/ holds the sources the deploy-*.yaml files are rendered from;
            # templates/ holds placeholders, not recipes
            if (
                "/vllm/" not in p
                or "/kustomize/" in p
                or os.path.relpath(p, a.recipes).startswith("templates/")
                or not f.endswith((".yaml", ".yml"))
            ):
                continue
            with open(p) as fh:
                if "kind: DynamoGraphDeployment\n" not in fh.read():
                    continue
            recipes.append(p)
    os.makedirs(a.dir, exist_ok=True)
    n = 0
    with open(os.path.join(a.dir, "cells.jsonl"), "w") as out:
        for p in sorted(recipes):
            rel = os.path.relpath(p, a.recipes)
            facts = recipe_facts(p)
            for sku in a.skus.split(","):
                cid = hashlib.sha1(f"{rel}|{sku}".encode()).hexdigest()[:10]
                cell = {
                    "id": cid,
                    "recipe": rel,
                    "path": os.path.abspath(p),
                    "sku": sku,
                    **facts,
                }
                out.write(json.dumps(cell) + "\n")
                n += 1
    print(f"{len(recipes)} recipes, {n} cells")


def best_goodput_per_gpu(metrics):
    gpus = metrics.get("usedGpus") or 0
    return metrics.get("goodput_output_throughput_tok_s", 0) / gpus if gpus else None


def candidate_summary(c):
    conds = {x["type"]: x for x in c.get("status", {}).get("conditions", [])}
    params = c.get("status", {}).get("parameters") or {}
    estimators = params.get("forward_pass_estimators") or {}
    perf = {}
    for role, est in estimators.items():
        prov = (est.get("diagnostics") or {}).get("provenance") or {}
        perf[role] = {
            "estimation": prov.get("selected_estimation_mode"),
            "database": prov.get("selected_database_mode"),
            "readiness": (est.get("diagnostics") or {}).get("readiness"),
            "failures": len(prov.get("selection_failures") or []),
        }
    m = c.get("status", {}).get("metrics") or {}
    return {
        "name": c["metadata"]["name"],
        "valid": conds.get("Valid", {}).get("status"),
        "deployable": conds.get("Deployable", {}).get("status"),
        "deployable_reason": conds.get("Deployable", {}).get("reason"),
        "deployable_message": (conds.get("Deployable", {}).get("message") or "")[:300],
        "gpus": m.get("usedGpus"),
        "goodput_per_gpu": best_goodput_per_gpu(m) if m else None,
        "sla": (m["goodput_completed_requests"] / m["completed_requests"])
        if m.get("completed_requests")
        else None,
        "perf": perf,
    }


TRANSIENT = re.compile(
    r"connection to the server .* was refused|failed to download openapi|connection refused|i/o timeout"
    r"|no matches for kind"  # a discovery cache from before the API server was reachable
    r"|: (unexpected )?EOF\b|read tcp |write tcp "  # a dropped port-forward mid-request
    r"|AlreadyExists"  # the delete before this create was lost the same way
)


def run_cell(cell, a, search):
    out = os.path.join(a.dir, "cells", cell["id"] + ".json")
    if os.path.exists(out):
        return "done"
    rec = {"cell": cell, "started": time.strftime("%FT%TZ", time.gmtime())}
    name = "sw-" + cell["id"]
    if cell.get("error") or not cell.get("model"):
        rec["request"] = {
            "ok": False,
            "reason": cell.get("error") or "no --model in recipe",
        }
        return finish(out, rec)
    s = copy.deepcopy(search)
    s["spec"]["model"]["name"] = cell["model"]
    hw = s["spec"]["hardware"]
    per_node = GPUS_PER_NODE.get(cell["sku"], 8)
    hw["gpu"]["sku"] = cell["sku"]
    need = -(-max(cell.get("gpus") or 0, a.budget) // per_node) * per_node
    hw["gpu"]["budget"] = need
    hw["numGpusPerNode"] = per_node
    over = s["spec"].setdefault("aisim", {}).setdefault("inputOverrides", {})
    over.setdefault("engine", {}).pop("context_length", None)  # the recipe sets it
    over["optimizer"] = {
        **over.get("optimizer", {}),
        "max_trials": a.trials,
        "parallelism": a.parallelism,
    }
    try:
        dgd = baseline_request.recipe_dgd(cell["path"])
        theta = a.rope_theta.get(cell["model"])
        req = baseline_request.build(s, dgd, name, "recipe", theta)
    except SystemExit as e:
        rec["request"] = {"ok": False, "reason": str(e)}
        return finish(out, rec)
    rec["request"] = {"ok": True, "name": name, "budget": need}
    body = yaml.safe_dump(req)
    kubectl("delete", "dgdr", name, "--ignore-not-found", "--wait=true", check=False)
    r = kubectl("create", "-f", "-", stdin=body, check=False)
    if r.returncode:
        if TRANSIENT.search(
            r.stderr
        ):  # API server unreachable: not an admission verdict
            raise RuntimeError(r.stderr.strip()[:500])
        rec["request"] = {"ok": False, "reason": "admission: " + r.stderr.strip()[:500]}
        return finish(out, rec)
    deadline = time.time() + a.timeout
    run = None
    while time.time() < deadline:
        time.sleep(15)
        runs = json.loads(kubectl("get", "dgdrrun", "-o", "json").stdout)["items"]
        mine = [
            x
            for x in runs
            if any(
                o.get("name") == name for o in x["metadata"].get("ownerReferences", [])
            )
        ]
        if mine and mine[0].get("status", {}).get("phase") in ("Succeeded", "Failed"):
            run = mine[0]
            break
        if not mine:
            dgdr = json.loads(kubectl("get", "dgdr", name, "-o", "json").stdout)
            bad = [
                c
                for c in dgdr.get("status", {}).get("conditions", [])
                if c.get("status") == "False" and c.get("type") in ("Accepted", "Valid")
            ]
            if bad:
                rec["run"] = {
                    "phase": "NotStarted",
                    "reason": f"{bad[0]['type']}: {bad[0].get('message', '')[:400]}",
                }
                break
        run = mine[0] if mine else None
    if "run" not in rec:
        st = (run or {}).get("status", {})
        conds = st.get("conditions", [])
        rec["run"] = {
            "phase": st.get("phase") or "Timeout",
            "reason": "; ".join(
                f"{c['type']}={c.get('reason')}: {c.get('message', '')[:300]}"
                for c in conds
                if c.get("status") != "True" or st.get("phase") == "Failed"
            ),
            "engine": ((st.get("aisim") or {}).get("input") or {}).get("engine"),
            "rope": (
                ((st.get("aisim") or {}).get("input") or {}).get("dgdr_run") or {}
            ).get("rope_parameters"),
        }
        base = (st.get("baseline") or {}).get("metrics") or {}
        rec["baseline"] = {
            "goodput_per_gpu": best_goodput_per_gpu(base) if base else None,
            "gpus": base.get("usedGpus"),
            "sla": (base["goodput_completed_requests"] / base["completed_requests"])
            if base.get("completed_requests")
            else None,
            "error": (st.get("baseline") or {}).get("error"),
        }
        cands = []
        for ref in st.get("candidateRefs") or []:
            r = kubectl("get", "dgdc", ref["name"], "-o", "json", check=False)
            if r.returncode == 0:
                cands.append(candidate_summary(json.loads(r.stdout)))
        rec["candidates"] = cands
        if run is not None and st.get("phase") == "Failed":
            job = (st.get("jobRef") or {}).get("name")
            if job:
                logs = kubectl(
                    "logs", f"job/{job}", "-c", "sweeper", "--tail=80", check=False
                )
                lines = [x for x in logs.stdout.splitlines() if x.strip()]
                errs = [x for x in lines if re.search(r"error|exception|fail", x, re.I)]
                rec["run"]["log_errors"] = [x[:400] for x in errs[-8:]]
                rec["run"]["log_tail"] = "\n".join(lines[-15:])[-3000:]
    kubectl("delete", "dgdr", name, "--ignore-not-found", "--wait=false", check=False)
    return finish(out, rec)


def finish(out, rec):
    rec["finished"] = time.strftime("%FT%TZ", time.gmtime())
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(out + ".tmp", out)
    return (rec.get("run") or {}).get("phase") or "no-request"


def run(a):
    with open(a.search) as f:
        search = yaml.safe_load(f)
    with open(os.path.join(a.dir, "cells.jsonl")) as f:
        cells = [json.loads(line) for line in f]
    if a.only:
        cells = [c for c in cells if c["id"] in a.only.split(",")]
    if a.limit:
        cells = cells[: a.limit]
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        futs = {ex.submit(run_cell, c, a, search): c for c in cells}
        for fut in cf.as_completed(futs):
            c = futs[fut]
            try:
                res = fut.result()
            except Exception as e:  # recorded, never fatal to the sweep
                res = f"error: {e}"
                # Kept apart from cells/ so the next `run` retries the cell.
                edir = os.path.join(a.dir, "errors")
                os.makedirs(edir, exist_ok=True)
                with open(os.path.join(edir, c["id"] + ".txt"), "w") as f:
                    f.write(str(e))
            print(
                f"{time.strftime('%T')} {c['id']} {c['sku']:<20} {c['recipe']}: {res}",
                flush=True,
            )


def matrix(a):
    rows = []
    cdir = os.path.join(a.dir, "cells")
    with open(os.path.join(a.dir, "cells.jsonl")) as f:
        cells = [json.loads(line) for line in f]
    for c in cells:
        p = os.path.join(cdir, c["id"] + ".json")
        rec = json.load(open(p)) if os.path.exists(p) else None
        rows.append((c, rec))

    def cell_text(c, rec):
        if rec is None:
            err = os.path.join(a.dir, "errors", c["id"] + ".txt")
            if os.path.exists(err):
                reason = open(err).read().strip().splitlines()[-1][:120]
                return ["not run: " + reason] + [""] * 6
            return ["not run"] + [""] * 6
        req = rec["request"]
        if not req["ok"]:
            return ["no: " + req["reason"][:120]] + [""] * 6
        run = rec.get("run", {})
        cands = rec.get("candidates", [])
        valid = sum(x["valid"] == "True" for x in cands)
        dep = sum(x["deployable"] == "True" for x in cands)
        modes = sorted(
            {
                f"{v['estimation']}/{v['database']}"
                for x in cands
                for v in x["perf"].values()
                if v.get("estimation")
            }
        )
        eng = run.get("engine") or {}
        kept = []
        want = c["flags"].get("--max-model-len")
        if want:
            kept.append(
                f"ctx {want}→{eng.get('context_length')}"
                + ("" if str(eng.get("context_length")) == str(want) else " ✗")
            )
        if c["flags"].get("--hf-overrides"):
            kept.append("rope " + ("kept" if run.get("rope") else "✗ lost"))
        if c["flags"].get("--quantization"):
            kept.append("quant " + c["flags"]["--quantization"] + " (not simulated)")
        b = (rec.get("baseline") or {}).get("goodput_per_gpu")
        best = max((x["goodput_per_gpu"] or 0 for x in cands), default=0)
        delta = f"{best / b:.2f}×" if b and best else ("-" if not b else "0")
        reason = (
            "" if run.get("phase") == "Succeeded" else (run.get("reason") or "")[:160]
        )
        return [
            "yes",
            run.get("phase", "-") + (f" ({reason})" if reason else ""),
            f"{valid}/{dep} of {len(cands)}",
            "; ".join(kept) or "-",
            ", ".join(modes) or "-",
            delta,
            str(rec.get("baseline", {}).get("error") or "")[:120],
        ]

    lines = [
        "# GPU-free coverage sweep",
        "",
        "Evaluation only. One DGDR Run per recipe × GPU type; built by sweep.py.",
        "Columns: Request generated; Run outcome; Candidates Valid/Deployable; recipe facts kept;",
        "perf model (estimation/database); best Candidate goodput/GPU ÷ recipe's; baseline error.",
        "Deployable is a GPU-fit check only for GPU types this cluster does not have.",
        "",
        "| Recipe | GPU | GPUs | Request | Run | Valid/Deployable | Facts kept | Perf model | Δ vs recipe | Baseline error |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c, rec in rows:
        lines.append(
            f"| {c['recipe']} | {c['sku']} | {c.get('gpus', '')} | "
            + " | ".join(
                x.replace("|", "/").replace("\n", " ") for x in cell_text(c, rec)
            )
            + " |"
        )
    with open(os.path.join(a.dir, "MATRIX.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    done = sum(r is not None for _, r in rows)
    print(f"{done}/{len(rows)} cells recorded -> {a.dir}/MATRIX.md")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("dir")
    p.add_argument("--recipes", default=os.path.join(HERE, "..", "..", "recipes"))
    p.add_argument("--skus", default=SKUS)
    r = sub.add_parser("run")
    r.add_argument("dir")
    r.add_argument("--search", required=True)
    r.add_argument("--concurrency", type=int, default=4)
    r.add_argument("--trials", type=int, default=32)
    r.add_argument("--parallelism", type=int, default=4)
    r.add_argument("--budget", type=int, default=16, help="GPU budget floor")
    r.add_argument("--timeout", type=int, default=1800)
    r.add_argument(
        "--rope-theta",
        action="append",
        default=[],
        metavar="MODEL=THETA",
        help="rope_theta for a model whose recipes set RoPE scaling without it",
    )
    r.add_argument("--only", help="comma-separated cell ids")
    r.add_argument("--limit", type=int)
    m = sub.add_parser("matrix")
    m.add_argument("dir")
    a = ap.parse_args()
    if a.cmd == "run":
        a.rope_theta = {
            k: float(v) for k, _, v in (x.partition("=") for x in a.rope_theta)
        }
    {"plan": plan, "run": run, "matrix": matrix}[a.cmd](a)


if __name__ == "__main__":
    main()
