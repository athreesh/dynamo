/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	nvidiacomv1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/imageprobe"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// DGDCConditionDeployable reports GPU-free preflight checks: whether the Candidate's DGD,
// applied unchanged now, references only objects that exist, names images its pull secrets can
// pull, fits the cluster's GPU nodes, and has an RDMA fabric for disaggregated KV transfer. False names every failed check;
// Unknown (PreflightIncomplete) means nothing failed but a required check could not run
// (listed in the message); True means every check ran and passed. Re-evaluated periodically.
const DGDCConditionDeployable = "Deployable"

const (
	dgdcPreflightReasonPassed          = "PreflightPassed"
	dgdcPreflightReasonIncomplete      = "PreflightIncomplete"
	dgdcPreflightReasonMissingRef      = "MissingReference"
	dgdcPreflightReasonImage           = "ImageNotPullable"
	dgdcPreflightReasonNoRDMA          = "NoRDMAForDisaggregatedKV"
	dgdcPreflightReasonInsufficientGPU = "NoNodeFitsWorker"
	dgdcPreflightReasonUnparseable     = "SpecUnreadable"
	dgdcPreflightInterval              = 2 * time.Minute
	dgdcImageProbeTTL                  = 10 * time.Minute
	dgdcContextClampAnnotation         = "nvidia.com/dgdr-context-clamp"
	// dgdcNodeGPUsAnnotation is the cluster profile's GPUs per node (capacity.gpusPerNode),
	// used for GPU fit when no visible node reports nvidia.com/gpu.
	dgdcNodeGPUsAnnotation = "nvidia.com/dgdr-node-gpus"
	gpuResourceName        = "nvidia.com/gpu"
)

// rdmaResource reports whether a container resource name is an RDMA device plugin resource.
func rdmaResource(name string) bool {
	return name == "vpc.amazonaws.com/efa" || name == "nvidia.com/hostdev" ||
		strings.HasPrefix(name, "rdma/") || strings.HasPrefix(name, "nvidia.com/sriov")
}

// dgdcPreflightFacts are the cluster lookups preflight needs; split out so the checks stay pure.
type dgdcPreflightFacts struct {
	// exists reports whether a namespaced object of kind (PersistentVolumeClaim, Secret, ConfigMap) exists.
	exists func(kind, name string) (bool, error)
	// maxNodeGPUs is the largest nvidia.com/gpu allocatable on any node, or 0 when no node reports GPUs.
	maxNodeGPUs int64
	// probeImage asks the image's registry whether the namespace's pull secrets can pull it;
	// nil leaves image pullability unchecked.
	probeImage func(image string) imageprobe.Result
}

type dgdcPreflightProblem struct {
	reason  string
	message string
}

type dgdcRef struct{ kind, name string }

// dgdcPreflight runs the GPU-free checks over one Candidate spec (a DGD spec) and returns the
// Deployable condition. Problems are ordered by severity; the first one sets the reason.
func dgdcPreflight(spec map[string]any, annotations map[string]string, facts dgdcPreflightFacts) (metav1.Condition, error) {
	components, _ := spec["components"].([]any)
	var problems []dgdcPreflightProblem
	var notes []string
	// Required checks this controller could not run; any of them keeps the result Unknown.
	var unchecked []string

	refs := map[dgdcRef]bool{}
	images := map[string]bool{}
	hasPrefill, hasDecode := false, false
	var workersWithoutRDMA []string
	var maxWorkerGPUs int64
	maxWorker := ""
	for _, raw := range components {
		component, ok := raw.(map[string]any)
		if !ok {
			continue
		}
		name, _ := component["name"].(string)
		kind, _ := component["type"].(string)
		hasPrefill = hasPrefill || kind == "prefill"
		hasDecode = hasDecode || kind == "decode"
		podSpec := nestedMap(component, "podTemplate", "spec")
		collectPodRefs(podSpec, refs)
		for _, key := range []string{"containers", "initContainers"} {
			list, _ := podSpec[key].([]any)
			for _, rawContainer := range list {
				container, _ := rawContainer.(map[string]any)
				if image, _ := container["image"].(string); image != "" {
					images[image] = true
				}
			}
		}
		containers, _ := podSpec["containers"].([]any)
		for _, rawContainer := range containers {
			container, ok := rawContainer.(map[string]any)
			if !ok || container["name"] != "main" && len(containers) > 1 {
				continue
			}
			limits := nestedMap(container, "resources", "limits")
			requests := nestedMap(container, "resources", "requests")
			gpus := quantityInt(limits[gpuResourceName])
			if gpus == 0 {
				gpus = quantityInt(requests[gpuResourceName])
			}
			if gpus > maxWorkerGPUs {
				maxWorkerGPUs, maxWorker = gpus, name
			}
			if kind == "prefill" || kind == "decode" {
				rdma := false
				for resource := range limits {
					rdma = rdma || rdmaResource(resource)
				}
				for resource := range requests {
					rdma = rdma || rdmaResource(resource)
				}
				if !rdma {
					workersWithoutRDMA = append(workersWithoutRDMA, name)
				}
			}
		}
	}

	var missing []string
	for _, ref := range sortedRefs(refs) {
		found, err := facts.exists(ref.kind, ref.name)
		if err != nil {
			return metav1.Condition{}, err
		}
		if !found {
			missing = append(missing, ref.kind+" "+ref.name)
		}
	}
	if len(missing) > 0 {
		problems = append(problems, dgdcPreflightProblem{dgdcPreflightReasonMissingRef, fmt.Sprintf(
			"missing in this namespace: %s; create them, mark the reference optional, or remove it with a Request override",
			strings.Join(missing, ", "))})
	}
	if facts.probeImage == nil {
		unchecked = append(unchecked, "image pullability")
	} else {
		var refused, undecided []string
		for _, image := range sortedKeys(images) {
			result := facts.probeImage(image)
			switch {
			case result.Found:
			case result.Definite:
				refused = append(refused, image+" ("+result.Detail+")")
			default:
				undecided = append(undecided, image+": "+result.Detail)
			}
		}
		if len(refused) > 0 {
			problems = append(problems, dgdcPreflightProblem{dgdcPreflightReasonImage, fmt.Sprintf(
				"cannot pull %s with this namespace's pull secrets; fix the tag or add a kubernetes.io/dockerconfigjson Secret for the registry",
				strings.Join(refused, ", "))})
		}
		if len(undecided) > 0 {
			unchecked = append(unchecked, "image pullability ("+strings.Join(undecided, "; ")+")")
		}
	}
	unchecked = append(unchecked, "engine argument parsing")
	if hasPrefill && hasDecode && len(workersWithoutRDMA) > 0 {
		sort.Strings(workersWithoutRDMA)
		problems = append(problems, dgdcPreflightProblem{dgdcPreflightReasonNoRDMA, fmt.Sprintf(
			"disaggregated workers %s request no RDMA device, so KV transfer between nodes falls back to TCP "+
				"(measured on H100: p50 TTFT 41.5 s vs 0.42 s over EFA); add the fabric to the platform cluster profile",
			strings.Join(workersWithoutRDMA, ", "))})
	}
	nodeGPUs, nodeSource := facts.maxNodeGPUs, "the largest node has %d allocatable"
	if stated, err := strconv.ParseInt(annotations[dgdcNodeGPUsAnnotation], 10, 64); nodeGPUs == 0 && err == nil && stated > 0 {
		nodeGPUs, nodeSource = stated, "the cluster profile states %d per node"
	}
	switch {
	case maxWorkerGPUs == 0:
	case nodeGPUs == 0:
		unchecked = append(unchecked, "GPU fit (no visible node reports nvidia.com/gpu and the cluster profile states no capacity)")
	case maxWorkerGPUs > nodeGPUs:
		problems = append(problems, dgdcPreflightProblem{dgdcPreflightReasonInsufficientGPU, fmt.Sprintf(
			"worker %s needs %d GPUs on one node but "+nodeSource,
			maxWorker, maxWorkerGPUs, nodeGPUs)})
	}
	// Both sources bound one worker's size. Neither knows the GPUs free now or whether all
	// workers fit together, so current availability stays a required, unchecked check.
	if maxWorkerGPUs > 0 {
		unchecked = append(unchecked, "current GPU availability (free GPUs on eligible nodes for all workers together)")
	}
	if clamp := annotations[dgdcContextClampAnnotation]; clamp != "" {
		notes = append(notes, "context clamped: "+clamp)
	}
	notes = append(notes, "not checked: "+strings.Join(unchecked, ", "))

	// True only when every required check ran and passed; skipped checks make the result
	// Unknown (PreflightIncomplete) rather than an unearned pass.
	condition := metav1.Condition{Type: DGDCConditionDeployable, Status: metav1.ConditionTrue, Reason: dgdcPreflightReasonPassed}
	if len(unchecked) > 0 {
		condition.Status, condition.Reason = metav1.ConditionUnknown, dgdcPreflightReasonIncomplete
	}
	var parts []string
	if len(problems) > 0 {
		condition.Status, condition.Reason = metav1.ConditionFalse, problems[0].reason
		for _, problem := range problems {
			parts = append(parts, problem.reason+": "+problem.message)
		}
	}
	condition.Message = strings.Join(append(parts, notes...), "; ")
	return condition, nil
}

func collectPodRefs(podSpec map[string]any, refs map[dgdcRef]bool) {
	volumes, _ := podSpec["volumes"].([]any)
	for _, raw := range volumes {
		volume, _ := raw.(map[string]any)
		if claim := nestedMap(volume, "persistentVolumeClaim"); claim != nil {
			addRef(refs, "PersistentVolumeClaim", claim["claimName"], false)
		}
		if secret := nestedMap(volume, "secret"); secret != nil {
			addRef(refs, "Secret", secret["secretName"], secret["optional"] == true)
		}
		if configMap := nestedMap(volume, "configMap"); configMap != nil {
			addRef(refs, "ConfigMap", configMap["name"], configMap["optional"] == true)
		}
	}
	for _, key := range []string{"containers", "initContainers"} {
		containers, _ := podSpec[key].([]any)
		for _, raw := range containers {
			container, _ := raw.(map[string]any)
			envFrom, _ := container["envFrom"].([]any)
			for _, rawSource := range envFrom {
				source, _ := rawSource.(map[string]any)
				if ref := nestedMap(source, "secretRef"); ref != nil {
					addRef(refs, "Secret", ref["name"], ref["optional"] == true)
				}
				if ref := nestedMap(source, "configMapRef"); ref != nil {
					addRef(refs, "ConfigMap", ref["name"], ref["optional"] == true)
				}
			}
			env, _ := container["env"].([]any)
			for _, rawVar := range env {
				variable, _ := rawVar.(map[string]any)
				if ref := nestedMap(variable, "valueFrom", "secretKeyRef"); ref != nil {
					addRef(refs, "Secret", ref["name"], ref["optional"] == true)
				}
				if ref := nestedMap(variable, "valueFrom", "configMapKeyRef"); ref != nil {
					addRef(refs, "ConfigMap", ref["name"], ref["optional"] == true)
				}
			}
		}
	}
}

func addRef(refs map[dgdcRef]bool, kind string, name any, optional bool) {
	if text, ok := name.(string); ok && text != "" && !optional {
		refs[dgdcRef{kind, text}] = true
	}
}

func sortedKeys(set map[string]bool) []string {
	out := make([]string, 0, len(set))
	for key := range set {
		out = append(out, key)
	}
	sort.Strings(out)
	return out
}

func sortedRefs(refs map[dgdcRef]bool) []dgdcRef {
	out := make([]dgdcRef, 0, len(refs))
	for ref := range refs {
		out = append(out, ref)
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].kind != out[j].kind {
			return out[i].kind < out[j].kind
		}
		return out[i].name < out[j].name
	})
	return out
}

func nestedMap(object map[string]any, path ...string) map[string]any {
	current := object
	for _, key := range path {
		if current == nil {
			return nil
		}
		next, _ := current[key].(map[string]any)
		current = next
	}
	return current
}

func quantityInt(value any) int64 {
	switch v := value.(type) {
	case string:
		n, _ := strconv.ParseInt(v, 10, 64)
		return n
	case float64:
		return int64(v)
	case int64:
		return v
	}
	return 0
}

// DynamoGraphDeploymentCandidatePreflightReconciler keeps the Deployable condition current.
type DynamoGraphDeploymentCandidatePreflightReconciler struct {
	client.Client
	// APIReader reads referenced objects and nodes uncached, so preflight starts no
	// cluster-wide informers on Secrets or Nodes.
	APIReader client.Reader
	// HTTPClient reaches image registries; nil leaves image pullability unchecked.
	HTTPClient *http.Client
	// ImageRegistries are the platform-approved registry hosts preflight may contact; images
	// elsewhere stay unchecked, so a Candidate cannot direct the operator's requests.
	ImageRegistries []string

	probeMu    sync.Mutex
	probeCache map[string]dgdcImageProbe
}

type dgdcImageProbe struct {
	result imageprobe.Result
	at     time.Time
}

// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeploymentcandidates,verbs=get;list;watch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeploymentcandidates/status,verbs=get;update;patch
// +kubebuilder:rbac:groups="",resources=persistentvolumeclaims;secrets;configmaps;nodes,verbs=get;list;watch

func (r *DynamoGraphDeploymentCandidatePreflightReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	candidate := &nvidiacomv1beta2.DynamoGraphDeploymentCandidate{}
	if err := r.Get(ctx, req.NamespacedName, candidate); err != nil {
		return ctrl.Result{}, client.IgnoreNotFound(err)
	}
	var condition metav1.Condition
	var spec map[string]any
	if err := json.Unmarshal(candidate.Spec.Raw, &spec); err != nil || spec == nil {
		condition = metav1.Condition{Type: DGDCConditionDeployable, Status: metav1.ConditionFalse,
			Reason: dgdcPreflightReasonUnparseable, Message: fmt.Sprintf("Candidate spec is not a JSON object: %v", err)}
	} else {
		maxGPUs, err := r.maxNodeGPUs(ctx)
		if err != nil {
			return ctrl.Result{}, err
		}
		condition, err = dgdcPreflight(spec, candidate.Annotations, dgdcPreflightFacts{
			exists:      r.existsIn(ctx, candidate.Namespace),
			maxNodeGPUs: maxGPUs,
			probeImage:  r.imageProber(ctx, candidate.Namespace),
		})
		if err != nil {
			return ctrl.Result{}, err
		}
	}
	condition.ObservedGeneration = candidate.Generation
	existing := meta.FindStatusCondition(candidate.Status.Conditions, DGDCConditionDeployable)
	if existing == nil || existing.Status != condition.Status || existing.Reason != condition.Reason ||
		existing.Message != condition.Message || existing.ObservedGeneration != condition.ObservedGeneration {
		meta.SetStatusCondition(&candidate.Status.Conditions, condition)
		if err := r.Status().Update(ctx, candidate); err != nil {
			return ctrl.Result{}, client.IgnoreNotFound(err)
		}
	}
	return ctrl.Result{RequeueAfter: dgdcPreflightInterval}, nil
}

func (r *DynamoGraphDeploymentCandidatePreflightReconciler) existsIn(ctx context.Context, namespace string) func(kind, name string) (bool, error) {
	return func(kind, name string) (bool, error) {
		var object client.Object
		switch kind {
		case "PersistentVolumeClaim":
			object = &corev1.PersistentVolumeClaim{}
		case "Secret":
			object = &corev1.Secret{}
		case "ConfigMap":
			object = &corev1.ConfigMap{}
		default:
			return false, fmt.Errorf("unsupported reference kind %q", kind)
		}
		err := r.APIReader.Get(ctx, types.NamespacedName{Namespace: namespace, Name: name}, object)
		if apierrors.IsNotFound(err) {
			return false, nil
		}
		return err == nil, err
	}
}

// imageProber probes with every kubernetes.io/dockerconfigjson Secret in the namespace, which
// is what the operator attaches to the pods it renders for a registry. Only successes are
// cached (dgdcImageProbeTTL, per namespace and image), so a fixed tag or a new pull secret
// clears a failure at the next reconcile.
func (r *DynamoGraphDeploymentCandidatePreflightReconciler) imageProber(ctx context.Context, namespace string) func(string) imageprobe.Result {
	if r.HTTPClient == nil {
		return nil
	}
	var configs [][]byte
	var listErr error
	loaded := false
	return func(image string) imageprobe.Result {
		key := namespace + "/" + image
		r.probeMu.Lock()
		cached, ok := r.probeCache[key]
		r.probeMu.Unlock()
		if ok && time.Since(cached.at) < dgdcImageProbeTTL {
			return cached.result
		}
		ref, err := imageprobe.Parse(image)
		if err != nil {
			return imageprobe.Result{Definite: true, Detail: err.Error()}
		}
		if !r.approvedRegistry(ref.Registry) {
			return imageprobe.Result{Detail: "registry " + ref.Registry + " is not in security.preflightImageRegistries; not contacted"}
		}
		if !loaded {
			loaded = true
			secrets := &corev1.SecretList{}
			listErr = r.APIReader.List(ctx, secrets, client.InNamespace(namespace))
			for _, secret := range secrets.Items {
				if secret.Type == corev1.SecretTypeDockerConfigJson {
					configs = append(configs, secret.Data[corev1.DockerConfigJsonKey])
				}
			}
		}
		if listErr != nil {
			return imageprobe.Result{Detail: "listing pull secrets: " + listErr.Error()}
		}
		creds, err := imageprobe.CredentialsFor(ref.Registry, configs)
		if err != nil {
			return imageprobe.Result{Detail: err.Error()}
		}
		result := imageprobe.ProbeWith(ctx, r.HTTPClient, "https", ref, creds)
		if result.Found {
			r.probeMu.Lock()
			if r.probeCache == nil {
				r.probeCache = map[string]dgdcImageProbe{}
			}
			r.probeCache[key] = dgdcImageProbe{result: result, at: time.Now()}
			r.probeMu.Unlock()
		}
		return result
	}
}

// approvedRegistry matches a parsed registry host against ImageRegistries. Entries must be
// explicit hosts (config validation rejects others); an invalid one approves nothing.
func (r *DynamoGraphDeploymentCandidatePreflightReconciler) approvedRegistry(registry string) bool {
	for _, entry := range r.ImageRegistries {
		if host, err := imageprobe.RegistryHost(entry); err == nil && host == registry {
			return true
		}
	}
	return false
}

func (r *DynamoGraphDeploymentCandidatePreflightReconciler) maxNodeGPUs(ctx context.Context) (int64, error) {
	nodes := &corev1.NodeList{}
	if err := r.APIReader.List(ctx, nodes); err != nil {
		return 0, err
	}
	var best int64
	for _, node := range nodes.Items {
		if quantity, ok := node.Status.Allocatable[gpuResourceName]; ok && quantity.Value() > best {
			best = quantity.Value()
		}
	}
	return best, nil
}

func (r *DynamoGraphDeploymentCandidatePreflightReconciler) SetupWithManager(mgr ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(mgr).
		For(&nvidiacomv1beta2.DynamoGraphDeploymentCandidate{}).
		Named("dgdc-preflight").
		Complete(r)
}
