# Evaluation kit (measurement only; not part of the user workflow)

Measures what DGDR emits on real GPUs. Nothing here is needed to use DGDR.

- `env.sh`: kubeconfig, context and namespace (VCKUBE, CTX, NS; defaults are the aws-dev-02 vcluster).
- `model_check.sh`: one model's GPU check, step by step (`request`, `deploy`, `serve`, `down`); see its header.
- `client.yaml`: a CPU client Pod (`e2e-client`) with the model cache mounted for tokenizers.
- `put.sh LOCAL REMOTE`: copy a file into the client Pod (exec stream, checksum-verified).
- `smoke.py URL MODEL LONG_TOKENS`: non-streaming, streaming, and one long-prompt request.
- `replay.py TRACE URL OUT --model M --tokenizer M`: replay a Mooncake trace at its arrival times,
  preserving prefix sharing; per-request TTFT/ITL.
- `start-replay.sh` / `waitreplay.sh`: run replay.py in the client Pod in the background and wait.
- `phases.py RESULTS`: SLA attainment (TTFT <= 2000 ms, per-token ITL <= 25 ms) per phase.
- `export-dgd.sh CANDIDATE NAME`: a Candidate as a v1beta1 DGD, spec unchanged.
- `monitor.sh DGD OUT.tsv` / `gpuhours.py OUT.tsv`: worker replicas, Pods and GPUs every 15 s; GPU-hours.
- `waitdgd.sh DGD`: wait for state `successful`.

Traces come from `../eval_traces.py` (step, cycle, mismatch, window); predicted vs measured from
`../pred_vs_measured.py`.
