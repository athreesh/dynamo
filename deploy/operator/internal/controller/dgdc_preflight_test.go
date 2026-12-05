/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"encoding/json"
	"strings"
	"testing"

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
		!strings.Contains(condition.Message, "GPU fit (no visible node reports nvidia.com/gpu)") ||
		!strings.Contains(condition.Message, "context clamped: clamped to 40960") {
		t.Fatalf("condition = %+v, want incomplete with notes", condition)
	}
}
