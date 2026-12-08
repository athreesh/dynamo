/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/imageprobe"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

// preflightSpec is a 1P1D Candidate spec shaped like the aws-dev-02 profile output.
func preflightSpec(t *testing.T, workerLimits string, extraVolume string) map[string]any {
	t.Helper()
	worker := func(name string) string {
		return `{"name":"` + name + `","type":"` + name + `","podTemplate":{"spec":{
			"volumes":[{"name":"model-cache","persistentVolumeClaim":{"claimName":"model-cache"}}` + extraVolume + `],
			"containers":[{"name":"main","envFrom":[{"secretRef":{"name":"hf-token-secret","optional":true}}],
			"resources":{"limits":` + workerLimits + `}}]}}}`
	}
	raw := `{"components":[{"name":"Frontend","type":"frontend","podTemplate":{"spec":{"containers":[{"name":"main"}]}}},` +
		worker("prefill") + `,` + worker("decode") + `]}`
	var spec map[string]any
	if err := json.Unmarshal([]byte(raw), &spec); err != nil {
		t.Fatalf("spec: %v", err)
	}
	return spec
}

// preflightFactsWith gives one idle node with maxGPUs GPUs, or none when maxGPUs is 0.
func preflightFactsWith(existing map[string]bool, maxGPUs int64) dgdcPreflightFacts {
	facts := dgdcPreflightFacts{
		exists:       func(kind, name string) (bool, error) { return existing[kind+"/"+name], nil },
		availability: "no visible node reports nvidia.com/gpu",
	}
	if maxGPUs > 0 {
		facts.gpuNodes, facts.availability = []dgdcGPUNode{{Name: "n0", Allocatable: maxGPUs, Free: maxGPUs}}, ""
	}
	return facts
}

const efaLimits = `{"nvidia.com/gpu":"4","vpc.amazonaws.com/efa":"16"}`

func TestDGDCPreflightIsIncompleteWhenNothingFailsButChecksAreSkipped(t *testing.T) {
	condition, err := dgdcPreflight(preflightSpec(t, efaLimits, ""), nil,
		preflightFactsWith(map[string]bool{"PersistentVolumeClaim/model-cache": true}, 8))
	// Image and argument checks never run here, so a clean Candidate is Unknown, not True.
	if err != nil || condition.Status != metav1.ConditionUnknown || condition.Reason != dgdcPreflightReasonIncomplete ||
		!strings.Contains(condition.Message, "not checked: image pullability, engine argument parsing") ||
		strings.Contains(condition.Message, "GPU fit") {
		t.Fatalf("condition = %+v, err %v; want PreflightIncomplete listing only images and args (optional hf-token-secret ignored)", condition, err)
	}
}

func TestDGDCPreflightReportsMissingPVC(t *testing.T) {
	condition, _ := dgdcPreflight(preflightSpec(t, efaLimits, ""), nil, preflightFactsWith(nil, 8))
	if condition.Status != metav1.ConditionFalse || condition.Reason != dgdcPreflightReasonMissingRef ||
		!strings.Contains(condition.Message, "PersistentVolumeClaim model-cache") {
		t.Fatalf("condition = %+v, want MissingReference naming the PVC", condition)
	}
}

func TestDGDCPreflightReportsDisaggregationWithoutRDMA(t *testing.T) {
	condition, _ := dgdcPreflight(preflightSpec(t, `{"nvidia.com/gpu":"4"}`, ""), nil,
		preflightFactsWith(map[string]bool{"PersistentVolumeClaim/model-cache": true}, 8))
	if condition.Status != metav1.ConditionFalse || condition.Reason != dgdcPreflightReasonNoRDMA ||
		!strings.Contains(condition.Message, "decode, prefill") {
		t.Fatalf("condition = %+v, want NoRDMAForDisaggregatedKV naming both workers", condition)
	}
}

func TestDGDCPreflightListsEveryProblemAndReasonsByFirst(t *testing.T) {
	condition, _ := dgdcPreflight(preflightSpec(t, `{"nvidia.com/gpu":"16"}`,
		`,{"name":"cfg","configMap":{"name":"planner-config"}}`), nil, preflightFactsWith(nil, 8))
	for _, want := range []string{"MissingReference", "ConfigMap planner-config", "NoRDMAForDisaggregatedKV", "NoNodeFitsWorker", "16 GPUs"} {
		if !strings.Contains(condition.Message, want) {
			t.Fatalf("message %q lacks %q", condition.Message, want)
		}
	}
	if condition.Reason != dgdcPreflightReasonMissingRef {
		t.Fatalf("reason = %s, want the first problem", condition.Reason)
	}
}

func TestDGDCPreflightNotesUncheckedGPUsAndContextClamp(t *testing.T) {
	condition, _ := dgdcPreflight(preflightSpec(t, efaLimits, ""),
		map[string]string{dgdcContextClampAnnotation: "clamped to 40960"},
		preflightFactsWith(map[string]bool{"PersistentVolumeClaim/model-cache": true}, 0))
	if condition.Status != metav1.ConditionUnknown ||
		!strings.Contains(condition.Message, "GPU fit (no visible node reports nvidia.com/gpu and the cluster profile states no capacity)") ||
		!strings.Contains(condition.Message, "context clamped: clamped to 40960") {
		t.Fatalf("condition = %+v, want incomplete with notes", condition)
	}
}

func TestDGDCPreflightProbesEveryImage(t *testing.T) {
	spec := preflightSpec(t, efaLimits, "")
	for i, raw := range spec["components"].([]any) {
		container := nestedMap(raw.(map[string]any), "podTemplate", "spec")["containers"].([]any)[0].(map[string]any)
		container["image"] = []string{"nvcr.io/frontend:1", "nvcr.io/vllm:typo", "nvcr.io/vllm:typo"}[i]
	}
	results := map[string]imageprobe.Result{"nvcr.io/frontend:1": {Found: true, Definite: true}}
	var probed []string
	facts := preflightFactsWith(map[string]bool{"PersistentVolumeClaim/model-cache": true}, 8)
	facts.probeImage = func(image string) imageprobe.Result {
		probed = append(probed, image)
		return results[image]
	}
	check := func(want metav1.ConditionStatus, reason string, contains ...string) {
		t.Helper()
		condition, err := dgdcPreflight(spec, nil, facts)
		if err != nil || condition.Status != want || condition.Reason != reason {
			t.Fatalf("condition = %+v, err %v; want %s %s", condition, err, want, reason)
		}
		for _, text := range contains {
			if !strings.Contains(condition.Message, text) {
				t.Fatalf("message %q lacks %q", condition.Message, text)
			}
		}
	}
	results["nvcr.io/vllm:typo"] = imageprobe.Result{Definite: true, Detail: "registry has no such manifest"}
	check(metav1.ConditionFalse, dgdcPreflightReasonImage, "nvcr.io/vllm:typo (registry has no such manifest)")
	if strings.Join(probed, ",") != "nvcr.io/frontend:1,nvcr.io/vllm:typo" {
		t.Fatalf("probed %v; want each distinct image once, sorted", probed)
	}
	results["nvcr.io/vllm:typo"] = imageprobe.Result{Detail: "dial tcp: i/o timeout"}
	check(metav1.ConditionUnknown, dgdcPreflightReasonIncomplete, "image pullability (nvcr.io/vllm:typo: dial tcp: i/o timeout)")
	results["nvcr.io/vllm:typo"] = imageprobe.Result{Found: true, Definite: true}
	check(metav1.ConditionUnknown, dgdcPreflightReasonIncomplete, "not checked: engine argument parsing")
}

func TestDGDCPreflightUsesStatedCapacityWhenNodesReportNoGPUs(t *testing.T) {
	facts := preflightFactsWith(map[string]bool{"PersistentVolumeClaim/model-cache": true}, 0)
	stated := map[string]string{dgdcNodeGPUsAnnotation: "8"}
	condition, _ := dgdcPreflight(preflightSpec(t, efaLimits, ""), stated, facts)
	if condition.Status != metav1.ConditionUnknown || strings.Contains(condition.Message, "GPU fit (") ||
		!strings.Contains(condition.Message, "current GPU availability") {
		t.Fatalf("condition = %+v, want the size bound met and current availability unchecked", condition)
	}
	condition, _ = dgdcPreflight(preflightSpec(t, `{"nvidia.com/gpu":"16","vpc.amazonaws.com/efa":"16"}`, ""), stated, facts)
	if condition.Reason != dgdcPreflightReasonInsufficientGPU || !strings.Contains(condition.Message, "cluster profile states 8 per node") {
		t.Fatalf("condition = %+v, want NoNodeFitsWorker against the stated capacity", condition)
	}
	// A visible node wins over the statement.
	condition, _ = dgdcPreflight(preflightSpec(t, efaLimits, ""), stated,
		preflightFactsWith(map[string]bool{"PersistentVolumeClaim/model-cache": true}, 2))
	if condition.Reason != dgdcPreflightReasonInsufficientGPU || !strings.Contains(condition.Message, "largest node has 2") {
		t.Fatalf("condition = %+v, want live nodes to win", condition)
	}
}

func TestDGDCPreflightContactsOnlyApprovedRegistries(t *testing.T) {
	r := &DynamoGraphDeploymentCandidatePreflightReconciler{ImageRegistries: []string{"nvcr.io", "docker.io"}}
	unqualified := &DynamoGraphDeploymentCandidatePreflightReconciler{ImageRegistries: []string{"", "myregistry"}}
	if unqualified.approvedRegistry("registry-1.docker.io") {
		t.Fatal("blank or unqualified entries must not approve Docker Hub")
	}
	for registry, want := range map[string]bool{"nvcr.io": true, "registry-1.docker.io": true, "ghcr.io": false, "10.0.0.1:443": false} {
		if got := r.approvedRegistry(registry); got != want {
			t.Errorf("approvedRegistry(%q) = %v", registry, got)
		}
	}
	// The prober rejects before any request: no HTTP client call can happen for an unapproved host.
	r.HTTPClient = &http.Client{Transport: roundTripFunc(func(req *http.Request) (*http.Response, error) {
		t.Fatalf("unexpected request to %s", req.URL)
		return nil, nil
	})}
	result := r.imageProber(context.Background(), "dgdr")("evil.example:8443/x:1")
	if result.Definite || !strings.Contains(result.Detail, "not contacted") {
		t.Fatalf("result = %+v; want undecided and not contacted", result)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) { return f(req) }

func TestDGDCPreflightPlacesAllGPUWorkersOnFreeGPUs(t *testing.T) {
	spec := preflightSpec(t, efaLimits, "")
	components := spec["components"].([]any)
	components[2].(map[string]any)["replicas"] = float64(2)
	nestedMap(components[1].(map[string]any), "podTemplate", "spec")["nodeSelector"] = map[string]any{"pool": "a"}
	facts := preflightFactsWith(map[string]bool{"PersistentVolumeClaim/model-cache": true}, 8)
	check := func(nodes []dgdcGPUNode, reason string, contains string) {
		t.Helper()
		facts.gpuNodes = nodes
		condition, _ := dgdcPreflight(spec, nil, facts)
		if condition.Reason != reason || !strings.Contains(condition.Message, contains) {
			t.Fatalf("condition = %+v; want %s containing %q", condition, reason, contains)
		}
	}
	// 12 GPUs free in total, but the prefill pod may only use pool a and the two decode pods
	// cannot share a 4-free node with it.
	check([]dgdcGPUNode{{Name: "a", Labels: map[string]string{"pool": "a"}, Allocatable: 8, Free: 4},
		{Name: "b", Allocatable: 8, Free: 8}}, dgdcPreflightReasonIncomplete, "not checked")
	check([]dgdcGPUNode{{Name: "a", Labels: map[string]string{"pool": "a"}, Allocatable: 8, Free: 2},
		{Name: "b", Allocatable: 8, Free: 8}}, dgdcPreflightReasonGPUsBusy,
		"no free GPUs now for 1 of 1 prefill pods (4 GPUs each); 10 GPUs are free across 2 GPU nodes")
	check([]dgdcGPUNode{{Name: "a", Labels: map[string]string{"pool": "a"}, Allocatable: 8, Free: 8},
		{Name: "b", Allocatable: 8, Free: 3}}, dgdcPreflightReasonGPUsBusy, "1 of 2 decode pods")
	// An idle node is ineligible when cordoned or tainted, unless the pods tolerate it.
	cordoned := []dgdcGPUNode{{Name: "a", Labels: map[string]string{"pool": "a"}, Allocatable: 8, Free: 8, Unschedulable: true},
		{Name: "b", Allocatable: 8, Free: 8}}
	check(cordoned, dgdcPreflightReasonGPUsBusy, "1 of 1 prefill pods")
	tainted := []dgdcGPUNode{{Name: "a", Labels: map[string]string{"pool": "a"}, Allocatable: 8, Free: 8,
		Taints: []corev1.Taint{{Key: "maint", Effect: corev1.TaintEffectNoSchedule}}}, {Name: "b", Allocatable: 8, Free: 8}}
	check(tainted, dgdcPreflightReasonGPUsBusy, "1 of 1 prefill pods")
	nestedMap(components[1].(map[string]any), "podTemplate", "spec")["tolerations"] = []any{map[string]any{"key": "maint", "operator": "Exists"}}
	check(tainted, dgdcPreflightReasonIncomplete, "not checked")
	nestedMap(components[1].(map[string]any), "podTemplate", "spec")["affinity"] = map[string]any{"nodeAffinity": map[string]any{"x": 1}}
	check(tainted, dgdcPreflightReasonIncomplete, "node affinity of prefill is not evaluated")
	facts.availability = "the report is 5m0s old"
	check(nil, dgdcPreflightReasonIncomplete, "current GPU availability (the report is 5m0s old)")
}

func TestDGDCPreflightCountsFreeGPUsFromPodsOrReport(t *testing.T) {
	gpus := func(n string) corev1.ResourceList { return corev1.ResourceList{gpuResourceName: resource.MustParse(n)} }
	node := func(name string, n string) *corev1.Node {
		return &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: name}, Status: corev1.NodeStatus{Allocatable: gpus(n)}}
	}
	pod := func(name, node string, n string, phase corev1.PodPhase) *corev1.Pod {
		return &corev1.Pod{ObjectMeta: metav1.ObjectMeta{Name: name, Namespace: "other"},
			Spec:   corev1.PodSpec{NodeName: node, Containers: []corev1.Container{{Name: "c", Resources: corev1.ResourceRequirements{Limits: gpus(n)}}}},
			Status: corev1.PodStatus{Phase: phase}}
	}
	objects := []client.Object{node("a", "8"), node("cpu", "0"), pod("run", "a", "3", corev1.PodRunning),
		pod("done", "a", "4", corev1.PodSucceeded), pod("queued", "", "8", corev1.PodPending)}
	r := &DynamoGraphDeploymentCandidatePreflightReconciler{APIReader: fake.NewClientBuilder().WithObjects(objects...).Build()}
	nodes, availability, err := r.gpuNodes(context.Background())
	if err != nil || availability != "" || len(nodes) != 1 || nodes[0].Free != 5 || nodes[0].Allocatable != 8 {
		t.Fatalf("nodes %+v, availability %q, err %v; want node a with 5 of 8 free", nodes, availability, err)
	}
	report := func(updated time.Time) *corev1.ConfigMap {
		return &corev1.ConfigMap{ObjectMeta: metav1.ObjectMeta{Namespace: "dynamo-system", Name: "gpus"},
			Data: map[string]string{dgdcGPUAvailabilityKey: `{"updated":"` + updated.UTC().Format(time.RFC3339) +
				`","nodes":[{"name":"h1","allocatable":8,"free":2}]}`}}
	}
	r.GPUAvailabilityConfigMap = "dynamo-system/gpus"
	if _, availability, _ = r.gpuNodes(context.Background()); !strings.Contains(availability, "not found") {
		t.Fatalf("availability %q; want the missing report named", availability)
	}
	r.APIReader = fake.NewClientBuilder().WithObjects(report(time.Now())).Build()
	if nodes, availability, _ = r.gpuNodes(context.Background()); availability != "" || len(nodes) != 1 || nodes[0].Free != 2 {
		t.Fatalf("nodes %+v, availability %q; want the report's node", nodes, availability)
	}
	r.APIReader = fake.NewClientBuilder().WithObjects(report(time.Now().Add(-10 * time.Minute))).Build()
	if _, availability, _ = r.gpuNodes(context.Background()); !strings.Contains(availability, "old") {
		t.Fatalf("availability %q; want a stale report refused", availability)
	}
}

// Greedy placement depends on node order; a miss without a proven shortage stays Unknown.
func TestDGDCPreflightGreedyMissIsNotAShortage(t *testing.T) {
	tolerant := dgdcGPUPods{component: "a", count: 1, gpus: 4, tolerations: []corev1.Toleration{{Key: "t", Operator: corev1.TolerationOpExists}}}
	plain := dgdcGPUPods{component: "b", count: 1, gpus: 4}
	free := dgdcGPUNode{Name: "free", Allocatable: 4, Free: 4}
	tainted := dgdcGPUNode{Name: "tainted", Allocatable: 4, Free: 4, Taints: []corev1.Taint{{Key: "t", Effect: corev1.TaintEffectNoSchedule}}}
	for _, nodes := range [][]dgdcGPUNode{{free, tainted}, {tainted, free}} {
		unplaced, proven := unplacedGPUPods([]dgdcGPUPods{tolerant, plain}, nodes)
		if proven {
			t.Fatalf("nodes %s,%s: %q reported as a proven shortage", nodes[0].Name, nodes[1].Name, unplaced)
		}
	}
	// Two untolerating pods and one untainted node: a real shortage.
	if unplaced, proven := unplacedGPUPods([]dgdcGPUPods{{component: "b", count: 2, gpus: 4}}, []dgdcGPUNode{free, tainted}); !proven {
		t.Fatalf("%q: want a proven shortage", unplaced)
	}
}

func TestDGDCPreflightPassesWithEveryCheckRun(t *testing.T) {
	facts := preflightFactsWith(map[string]bool{"PersistentVolumeClaim/model-cache": true}, 8)
	facts.probeImage = func(string) imageprobe.Result { return imageprobe.Result{Found: true, Definite: true} }
	facts.argCheck = &dgdcArgCheck{}
	condition, _ := dgdcPreflight(preflightSpec(t, efaLimits, ""), nil, facts)
	if condition.Status != metav1.ConditionTrue || condition.Reason != dgdcPreflightReasonPassed || condition.Message != "" {
		t.Fatalf("condition = %+v; want PreflightPassed with no notes", condition)
	}
}
