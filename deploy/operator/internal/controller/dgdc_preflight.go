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
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"

	nvidiacomv1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/imageprobe"
	"github.com/go-logr/logr"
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
	dgdcPreflightReasonGPUsBusy        = "GPUsNotFreeNow"
	dgdcPreflightReasonUnparseable     = "SpecUnreadable"
	dgdcPreflightInterval              = 2 * time.Minute
	dgdcImageProbeTTL                  = 10 * time.Minute
	dgdcContextClampAnnotation         = "nvidia.com/dgdr-context-clamp"
	// dgdcNodeGPUsAnnotation is the cluster profile's GPUs per node (capacity.gpusPerNode),
	// used for GPU fit when no visible node reports nvidia.com/gpu.
	dgdcNodeGPUsAnnotation = "nvidia.com/dgdr-node-gpus"
	gpuResourceName        = "nvidia.com/gpu"
	// dgdcGPUAvailabilityKey holds {"updated": RFC 3339, "nodes": [dgdcGPUNode]}; reports older
	// than dgdcGPUAvailabilityMaxAge leave current availability unchecked.
	dgdcGPUAvailabilityKey    = "nodes.json"
	dgdcGPUAvailabilityMaxAge = 3 * time.Minute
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
	// gpuNodes are the nodes that report nvidia.com/gpu, with what is allocatable and free now.
	gpuNodes []dgdcGPUNode
	// availability is empty when gpuNodes' free counts are current, else why they cannot be used.
	availability string
	// probeImage asks the image's registry whether the namespace's pull secrets can pull it;
	// nil leaves image pullability unchecked.
	probeImage func(image string) imageprobe.Result
	// argCheck is the engine-argument check pod's outcome; nil when the check is disabled.
	argCheck *dgdcArgCheck
}

// dgdcGPUNode is one GPU node: its labels (for nodeSelector), allocatable GPUs, and the GPUs
// not requested by any running or pending pod. It is also the availability ConfigMap's format.
type dgdcGPUNode struct {
	Name        string            `json:"name"`
	Labels      map[string]string `json:"labels,omitempty"`
	Allocatable int64             `json:"allocatable"`
	Free        int64             `json:"free"`
	// Unschedulable (cordoned) and NoSchedule/NoExecute Taints exclude the node for pods that
	// do not tolerate them.
	Unschedulable bool           `json:"unschedulable,omitempty"`
	Taints        []corev1.Taint `json:"taints,omitempty"`
}

// dgdcGPUPods is one component's GPU pods: how many, GPUs each, and where they may run.
type dgdcGPUPods struct {
	component    string
	count, gpus  int64
	nodeSelector map[string]string
	tolerations  []corev1.Toleration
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
	var gpuPods []dgdcGPUPods
	var affinityWorkers []string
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
			if gpus > 0 {
				count := int64(1)
				if replicas, ok := component["replicas"]; ok {
					count = quantityInt(replicas)
				}
				if nodes := quantityInt(nestedMap(component, "multinode")["nodeCount"]); nodes > 1 {
					count *= nodes
				}
				selector := map[string]string{}
				for key, value := range nestedMap(podSpec, "nodeSelector") {
					selector[key], _ = value.(string)
				}
				var tolerations []corev1.Toleration
				if raw, err := json.Marshal(podSpec["tolerations"]); err == nil {
					_ = json.Unmarshal(raw, &tolerations)
				}
				if len(nestedMap(podSpec, "affinity", "nodeAffinity")) > 0 {
					affinityWorkers = append(affinityWorkers, name)
				}
				gpuPods = append(gpuPods, dgdcGPUPods{name, count, gpus, selector, tolerations})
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
	switch {
	case facts.argCheck == nil:
		unchecked = append(unchecked, "engine argument parsing")
	default:
		if len(facts.argCheck.invalid) > 0 {
			problems = append(problems, dgdcPreflightProblem{dgdcPreflightReasonEngineArgs, fmt.Sprintf(
				"the worker image rejects the engine arguments: %s; fix them with a Request override",
				strings.Join(facts.argCheck.invalid, "; "))})
		}
		if len(facts.argCheck.undecided) > 0 {
			unchecked = append(unchecked, "engine argument parsing ("+strings.Join(facts.argCheck.undecided, "; ")+")")
		}
	}
	if hasPrefill && hasDecode && len(workersWithoutRDMA) > 0 {
		sort.Strings(workersWithoutRDMA)
		problems = append(problems, dgdcPreflightProblem{dgdcPreflightReasonNoRDMA, fmt.Sprintf(
			"disaggregated workers %s request no RDMA device, so KV transfer between nodes falls back to TCP "+
				"(measured on H100: p50 TTFT 41.5 s vs 0.42 s over EFA); add the fabric to the platform cluster profile",
			strings.Join(workersWithoutRDMA, ", "))})
	}
	var nodeGPUs int64
	for _, node := range facts.gpuNodes {
		nodeGPUs = max(nodeGPUs, node.Allocatable)
	}
	nodeSource := "the largest node has %d allocatable"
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
	switch {
	case maxWorkerGPUs == 0:
	case facts.availability != "":
		unchecked = append(unchecked, "current GPU availability ("+facts.availability+")")
	case len(affinityWorkers) > 0:
		unchecked = append(unchecked, "current GPU availability (node affinity of "+strings.Join(affinityWorkers, ", ")+" is not evaluated)")
	default:
		switch unplaced, proven := unplacedGPUPods(gpuPods, facts.gpuNodes); {
		case unplaced == "":
		case proven:
			problems = append(problems, dgdcPreflightProblem{dgdcPreflightReasonGPUsBusy, "no free GPUs now for " + unplaced +
				"; wait for GPUs to free up, or reduce replicas or GPUs per worker"})
		default:
			unchecked = append(unchecked, "current GPU availability (greedy placement found no fit for "+
				unplaced+", but no shortage is proven)")
		}
	}
	if clamp := annotations[dgdcContextClampAnnotation]; clamp != "" {
		notes = append(notes, "context clamped: "+clamp)
	}
	if len(unchecked) > 0 {
		notes = append(notes, "not checked: "+strings.Join(unchecked, ", "))
	}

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

// unplacedGPUPods places every GPU pod, largest first, on the first eligible node with enough
// free GPUs, and describes the pods that do not fit ("" when all do). Greedy placement can miss
// a fit, so proven is true only when shortageProven shows no placement exists. nodeSelector, taints and cordons are evaluated; callers leave pods with node
// affinity unchecked.
func unplacedGPUPods(pods []dgdcGPUPods, nodes []dgdcGPUNode) (string, bool) {
	free := make([]int64, len(nodes))
	var total int64
	for i, node := range nodes {
		free[i] = node.Free
		total += node.Free
	}
	sort.SliceStable(pods, func(i, j int) bool { return pods[i].gpus > pods[j].gpus })
	var unplaced []string
	for _, pod := range pods {
		var left int64
		for n := int64(0); n < pod.count; n++ {
			placed := false
			for i, node := range nodes {
				if free[i] >= pod.gpus && labelsMatch(node.Labels, pod.nodeSelector) && tolerates(node, pod.tolerations) {
					free[i] -= pod.gpus
					placed = true
					break
				}
			}
			if !placed {
				left++
			}
		}
		if left > 0 {
			unplaced = append(unplaced, fmt.Sprintf("%d of %d %s pods (%d GPUs each)", left, pod.count, pod.component, pod.gpus))
		}
	}
	if len(unplaced) == 0 {
		return "", false
	}
	return fmt.Sprintf("%s; %d GPUs are free across %d GPU nodes",
		strings.Join(unplaced, ", "), total, len(nodes)), shortageProven(pods, nodes)
}

// shortageProven checks necessary conditions for any placement: for every set of components
// (all sets up to 10 components, else each alone), their pods must fit, by GPU total and by pod
// count, into the free GPUs of the nodes at least one of them may use.
func shortageProven(pods []dgdcGPUPods, nodes []dgdcGPUNode) bool {
	eligible := make([][]bool, len(pods))
	for p, pod := range pods {
		eligible[p] = make([]bool, len(nodes))
		for n, node := range nodes {
			eligible[p][n] = labelsMatch(node.Labels, pod.nodeSelector) && tolerates(node, pod.tolerations)
		}
	}
	var sets []uint
	if len(pods) <= 10 {
		for set := uint(1); set < 1<<len(pods); set++ {
			sets = append(sets, set)
		}
	} else {
		for p := range pods {
			sets = append(sets, 1<<p)
		}
	}
	for _, set := range sets {
		var gpus, count, minGPUs, freeGPUs, slots int64
		for p, pod := range pods {
			if set&(1<<p) != 0 {
				gpus += pod.count * pod.gpus
				count += pod.count
				if minGPUs == 0 || pod.gpus < minGPUs {
					minGPUs = pod.gpus
				}
			}
		}
		for n, node := range nodes {
			for p := range pods {
				if set&(1<<p) != 0 && eligible[p][n] {
					freeGPUs += node.Free
					slots += node.Free / minGPUs
					break
				}
			}
		}
		if gpus > freeGPUs || count > slots {
			return true
		}
	}
	return false
}

// tolerates reports whether pods with these tolerations may be scheduled on the node; a
// cordoned node carries the node.kubernetes.io/unschedulable taint.
func tolerates(node dgdcGPUNode, tolerations []corev1.Toleration) bool {
	taints := node.Taints
	if node.Unschedulable {
		taints = append(slices.Clone(taints), corev1.Taint{Key: corev1.TaintNodeUnschedulable, Effect: corev1.TaintEffectNoSchedule})
	}
	for i := range taints {
		if taints[i].Effect == corev1.TaintEffectPreferNoSchedule {
			continue
		}
		if !slices.ContainsFunc(tolerations, func(t corev1.Toleration) bool {
			return t.ToleratesTaint(logr.Discard(), &taints[i], false)
		}) {
			return false
		}
	}
	return true
}

func labelsMatch(labels, selector map[string]string) bool {
	for key, value := range selector {
		if labels[key] != value {
			return false
		}
	}
	return true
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

	// GPUAvailabilityConfigMap ("namespace/name") holds a per-node free-GPU report to use
	// instead of listing nodes and pods, for operators that cannot see every pod.
	GPUAvailabilityConfigMap string
	// ArgumentCheckImages are the digest-pinned runtimes the argument check may run; empty
	// disables it. See security.preflightArgumentCheckImages.
	ArgumentCheckImages []string

	probeMu    sync.Mutex
	probeCache map[string]dgdcImageProbe
}

type dgdcImageProbe struct {
	result imageprobe.Result
	at     time.Time
}

// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeploymentcandidates,verbs=get;list;watch
// +kubebuilder:rbac:groups=nvidia.com,resources=dynamographdeploymentcandidates/status,verbs=get;update;patch
// +kubebuilder:rbac:groups="",resources=persistentvolumeclaims;secrets;configmaps;nodes;pods,verbs=get;list;watch
// +kubebuilder:rbac:groups="",resources=pods,verbs=create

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
		gpuNodes, availability, err := r.gpuNodes(ctx)
		if err != nil {
			return ctrl.Result{}, err
		}
		argCheck, err := r.argCheck(ctx, candidate, spec)
		if err != nil {
			return ctrl.Result{}, err
		}
		condition, err = dgdcPreflight(spec, candidate.Annotations, dgdcPreflightFacts{
			exists:       r.existsIn(ctx, candidate.Namespace),
			gpuNodes:     gpuNodes,
			availability: availability,
			probeImage:   r.imageProber(ctx, candidate.Namespace),
			argCheck:     argCheck,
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

// gpuNodes reads GPU nodes and their free GPUs. With GPUAvailabilityConfigMap set it reads
// the report there (written by something that sees every pod, e.g. outside a vcluster);
// otherwise it subtracts the GPU requests of every non-terminal pod from each node's allocatable.
func (r *DynamoGraphDeploymentCandidatePreflightReconciler) gpuNodes(ctx context.Context) ([]dgdcGPUNode, string, error) {
	if r.GPUAvailabilityConfigMap != "" {
		return r.reportedGPUNodes(ctx)
	}
	nodes := &corev1.NodeList{}
	if err := r.APIReader.List(ctx, nodes); err != nil {
		return nil, "", err
	}
	used := map[string]int64{}
	if len(nodes.Items) > 0 {
		pods := &corev1.PodList{}
		if err := r.APIReader.List(ctx, pods); err != nil {
			return nil, "", err
		}
		for _, pod := range pods.Items {
			if pod.Spec.NodeName != "" && pod.Status.Phase != corev1.PodSucceeded && pod.Status.Phase != corev1.PodFailed {
				used[pod.Spec.NodeName] += podGPURequest(&pod)
			}
		}
	}
	var result []dgdcGPUNode
	for _, node := range nodes.Items {
		quantity, ok := node.Status.Allocatable[gpuResourceName]
		if !ok || quantity.Value() == 0 {
			continue
		}
		result = append(result, dgdcGPUNode{Name: node.Name, Labels: node.Labels,
			Allocatable: quantity.Value(), Free: max(0, quantity.Value()-used[node.Name]),
			Unschedulable: node.Spec.Unschedulable, Taints: node.Spec.Taints})
	}
	if len(result) == 0 {
		return nil, "no visible node reports nvidia.com/gpu", nil
	}
	return result, "", nil
}

func (r *DynamoGraphDeploymentCandidatePreflightReconciler) reportedGPUNodes(ctx context.Context) ([]dgdcGPUNode, string, error) {
	namespace, name, _ := strings.Cut(r.GPUAvailabilityConfigMap, "/")
	configMap := &corev1.ConfigMap{}
	err := r.APIReader.Get(ctx, types.NamespacedName{Namespace: namespace, Name: name}, configMap)
	if apierrors.IsNotFound(err) {
		return nil, "ConfigMap " + r.GPUAvailabilityConfigMap + " not found", nil
	}
	if err != nil {
		return nil, "", err
	}
	var report struct {
		Updated time.Time     `json:"updated"`
		Nodes   []dgdcGPUNode `json:"nodes"`
	}
	if err := json.Unmarshal([]byte(configMap.Data[dgdcGPUAvailabilityKey]), &report); err != nil {
		return nil, "ConfigMap " + r.GPUAvailabilityConfigMap + " is not a GPU availability report: " + err.Error(), nil
	}
	if age := time.Since(report.Updated); age > dgdcGPUAvailabilityMaxAge {
		return report.Nodes, fmt.Sprintf("the report in ConfigMap %s is %s old", r.GPUAvailabilityConfigMap, age.Round(time.Second)), nil
	}
	return report.Nodes, "", nil
}

// podGPURequest is what the scheduler reserves: the larger of the summed containers and the
// largest init container.
func podGPURequest(pod *corev1.Pod) int64 {
	var sum, initMax int64
	for _, container := range pod.Spec.Containers {
		sum += containerGPUs(container)
	}
	for _, container := range pod.Spec.InitContainers {
		initMax = max(initMax, containerGPUs(container))
	}
	return max(sum, initMax)
}

func containerGPUs(container corev1.Container) int64 {
	if quantity, ok := container.Resources.Requests[gpuResourceName]; ok {
		return quantity.Value()
	}
	quantity := container.Resources.Limits[gpuResourceName]
	return quantity.Value()
}

func (r *DynamoGraphDeploymentCandidatePreflightReconciler) SetupWithManager(mgr ctrl.Manager) error {
	return ctrl.NewControllerManagedBy(mgr).
		For(&nvidiacomv1beta2.DynamoGraphDeploymentCandidate{}).
		Owns(&corev1.Pod{}).
		Named("dgdc-preflight").
		Complete(r)
}
