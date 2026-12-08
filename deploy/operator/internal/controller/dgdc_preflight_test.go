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

	"github.com/ai-dynamo/dynamo/deploy/operator/internal/imageprobe"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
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

func preflightFactsWith(existing map[string]bool, maxGPUs int64) dgdcPreflightFacts {
	return dgdcPreflightFacts{
		exists:      func(kind, name string) (bool, error) { return existing[kind+"/"+name], nil },
		maxNodeGPUs: maxGPUs,
	}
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
