# DGDR environment: dynamo-aws-dev-02 (H100, EFA)

Runs a v1beta2 DGDR platform in a vcluster (`dgdr-aws`) inside one host namespace, so the host's own
operator (1.5.0-rc.9, DGDR up to v1beta1) and CRDs are never touched.

| File | Purpose |
|---|---|
| `vcluster-values.yaml` | vcluster 0.31.3 (0.32+ fights the host's ephemeral-storage webhook; see the file); syncs PVs so one static PV can reach the shared model cache |
| `model-cache.yaml` | Static read-only PV + PVC `dgdr/model-cache` on the host's shared FSx (`hub/models--Qwen--Qwen3-32B`) |
| `platform-values.yaml` | This fork's platform chart; no etcd, NATS, Grove or KAI |
| `Dockerfile.operator`, `Dockerfile.planner`, `build-images.sh` | Thin images: fork code on top of the `20261130-9f1f082` nightlies, pushed to `ghcr.io/athreesh` |
| `install.sh`, `teardown.sh` | Idempotent setup and full removal. install.sh refuses a release on another vcluster chart version (vcluster cannot downgrade): run teardown.sh first |
| `docker-credential-gh-token` | Docker credential helper for ghcr.io that reads `gh auth token` per request and stores nothing (used by build-images.sh) |
| `vc-credential.sh` | kubectl exec plugin: vcluster client cert/key from the host Secret per call, so the kubeconfig stores no key |
| `check-images.sh` | GPU-free: operator flags and derived vLLM worker image for the install values, nightly or `TAG` (run by install.sh) |
| `search-aws.yaml` | The `search.yaml` Request with `sku: h100_sxm`, in namespace `dgdr` |

```bash
TAG=$(./build-images.sh | ...)   # or leave TAG unset for nightly images
TAG=fork-<sha> ./install.sh
KUBECONFIG=/tmp/vc-aws.kubeconfig kubectl apply -f search-aws.yaml
```

To score the AWS recipe as the baseline in the same Run (Run `status.baseline`, each Candidate's
`status.delta`, the recipe's 131k context and YaRN on every Candidate), generate the Request from
the search and the recipe file rather than editing YAML (Qwen3-32B's rope_theta is 1000000):

```bash
python3 ../../baseline_request.py search-aws.yaml \
  ../../../../recipes/qwen3-32b/vllm/cloud-providers/deploy-aws-p5.48xlarge.yaml \
  --name qwen-baseline-aws --rope-theta 1000000 > /tmp/qwen-baseline-aws.yaml
KUBECONFIG=/tmp/vc-aws.kubeconfig kubectl create -f /tmp/qwen-baseline-aws.yaml
```

The trace goes on PVC `dgdr/my-traces`: `./upload-trace.sh FILE`. Uploads through the vcluster port-forward break on long
streams; create a ConfigMap from the file (`kubectl create`, not `apply`: the last-applied
annotation exceeds 256 KiB) and copy it into the PVC with a one-shot pod.

Cluster-scoped objects on the host, all removed by `teardown.sh`: one PV
(`vcluster-dgdr-aws-model-cache-...`, reclaim Retain, FSx data untouched) and the vcluster's
ClusterRole/ClusterRoleBinding `vc-dgdr-aws-v-amaddipoti-dgdr-tryout`.
