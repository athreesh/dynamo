/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dgdrrunpublisher

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"k8s.io/apimachinery/pkg/runtime"
)

func TestLoadBaselineReadsTheEvaluatedPoint(t *testing.T) {
	dir := t.TempDir()
	writeSnapshot(t, dir, snapshotJSON(t, PhaseSucceeded, cand{id: "p", metrics: map[string]any{"ttft_ms": 500.0}}))
	baseline := LoadBaseline(dir)
	if baseline.Message != "" {
		t.Fatalf("message = %q", baseline.Message)
	}
	var metrics, parameters map[string]any
	if err := json.Unmarshal(baseline.Metrics.Raw, &metrics); err != nil || metrics["ttft_ms"] != 500.0 {
		t.Fatalf("metrics = %s (%v)", baseline.Metrics.Raw, err)
	}
	if err := json.Unmarshal(baseline.Parameters.Raw, &parameters); err != nil || parameters["tp"] != 2.0 {
		t.Fatalf("parameters = %s (%v)", baseline.Parameters.Raw, err)
	}
}

func TestLoadBaselineReportsWhyThereIsNone(t *testing.T) {
	for name, tc := range map[string]struct {
		data []byte
		want string
	}{
		"missing":   {nil, "no snapshot"},
		"invalid":   {[]byte("{not json"), "invalid"},
		"no metric": {snapshotJSON(t, PhaseSucceeded, cand{id: "p"}), "no point"},
	} {
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			if tc.data != nil {
				writeSnapshot(t, dir, tc.data)
			}
			baseline := LoadBaseline(dir)
			if baseline.Metrics != nil || !strings.Contains(baseline.Message, tc.want) {
				t.Fatalf("baseline = %+v, want message %q", baseline, tc.want)
			}
		})
	}
}

func TestLoadBaselineReportsTheEvaluatorExitStatus(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "baseline")
	if err := os.WriteFile(dir+BaselineExitCodeSuffix, []byte("3\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	if got := LoadBaseline(dir).Message; !strings.Contains(got, "exited with status 3") {
		t.Fatalf("message = %q", got)
	}
}

func TestBaselineEqualIgnoresEncoding(t *testing.T) {
	left := &v1beta2.DGDRRunBaseline{Name: "recipe", Metrics: &runtime.RawExtension{Raw: []byte(`{"a":1,"b":2}`)}}
	right := &v1beta2.DGDRRunBaseline{Name: "recipe", Metrics: &runtime.RawExtension{Raw: []byte(`{"b":2, "a":1.0}`)}}
	if !baselineEqual(left, right) {
		t.Fatal("re-encoded metrics must compare equal")
	}
	right.Name = "other"
	if baselineEqual(left, right) || baselineEqual(left, nil) || !baselineEqual(nil, nil) {
		t.Fatal("name and presence must count")
	}
}

func TestReconcileWritesTheBaselineOnceWithItsName(t *testing.T) {
	f := newFixture(t)
	run := f.currentRun()
	run.Spec.Baseline = &v1beta2.BaselineSpec{Name: "aws-recipe"}
	if err := f.c.Update(t.Context(), run); err != nil {
		t.Fatal(err)
	}
	f.r.Baseline = &v1beta2.DGDRRunBaseline{Metrics: &runtime.RawExtension{Raw: []byte(`{"ttft_ms":500}`)}}
	f.publish(snapshotJSON(t, PhaseRunning, cand{id: "a"}))
	f.mustReconcile()
	if ops := f.takeOps(); !reflect.DeepEqual(ops, []string{"status"}) {
		t.Fatalf("the baseline must be written before any Candidate, ops = %v", ops)
	}
	got := f.lastStatus().Baseline
	if got == nil || got.Name != "aws-recipe" || !rawEqual(got.Metrics, f.r.Baseline.Metrics) {
		t.Fatalf("baseline = %+v", got)
	}
	f.mustReconcile()
	if ops := f.takeOps(); len(ops) == 0 || ops[0] != "create:"+cn("a") {
		t.Fatalf("the Candidates follow the baseline, ops = %v", ops)
	}
	if got := f.lastStatus().Baseline; got == nil || got.Name != "aws-recipe" {
		t.Fatalf("the Candidate status write must keep the baseline, got %+v", got)
	}
	f.mustReconcile()
	if ops := f.takeOps(); len(ops) != 0 {
		t.Fatalf("an unchanged baseline must not be rewritten, ops = %v", ops)
	}
}

func TestBaselineSurvivesASweeperExitBeforeAnySnapshot(t *testing.T) {
	f := newFixture(t)
	f.r.Baseline = &v1beta2.DGDRRunBaseline{Message: "baseline evaluation exited with status 3"}
	f.exitSweeper(1)
	f.mustReconcile()
	if got := f.currentRun().Status.Baseline; got == nil || got.Message != f.r.Baseline.Message {
		t.Fatalf("run status.baseline = %+v", got)
	}
	if f.r.Completion.Finished() {
		t.Fatal("completion must wait until the baseline is visible")
	}
	f.mustReconcile()
	if !f.r.Completion.Finished() {
		t.Fatal("the publisher must finish after publishing the baseline")
	}
	if got := f.currentRun().Status.Baseline; got == nil {
		t.Fatal("finishing must not drop the baseline")
	}
}

func TestRunStatusApplyCarriesTheBaseline(t *testing.T) {
	status := RunStatus{Baseline: &v1beta2.DGDRRunBaseline{Name: "r", Message: "baseline evaluation produced no point"}}
	apply := buildRunStatusApply("ns", "run", "1", status)
	got, _ := apply.Object["status"].(map[string]any)["baseline"].(map[string]any)
	if !reflect.DeepEqual(got, map[string]any{"name": "r", "message": "baseline evaluation produced no point"}) {
		t.Fatalf("status.baseline = %v", got)
	}
}

func TestCandidateDeltaSubtractsMetricsAndListsChangedScalars(t *testing.T) {
	baseline := &v1beta2.DGDRRunBaseline{
		Name:       "recipe",
		Metrics:    &runtime.RawExtension{Raw: []byte(`{"mean_ttft_ms":500,"gpu_hours":2,"label":"x"}`)},
		Parameters: &runtime.RawExtension{Raw: []byte(`{"decode_tp":4,"prefill_tp":4,"backend":"vllm","nested":{"a":1}}`)},
	}
	delta := CandidateDelta(baseline,
		map[string]any{"decode_tp": int64(2), "prefill_tp": 4.0, "backend": "vllm", "nested": map[string]any{"a": 2}, "only_candidate": 1},
		map[string]any{"mean_ttft_ms": 400.0, "gpu_hours": int64(3), "label": "y", "only_candidate": 1.0})
	want := map[string]any{
		"baseline": "recipe",
		"metrics":  map[string]any{"mean_ttft_ms": -100.0, "gpu_hours": 1.0},
		"parameters": map[string]any{
			"decode_tp":      map[string]any{"baseline": 4.0, "candidate": int64(2)},
			"only_candidate": map[string]any{"candidate": 1},
		},
	}
	if !reflect.DeepEqual(delta, want) {
		t.Fatalf("delta = %v\nwant    %v", delta, want)
	}
	if CandidateDelta(&v1beta2.DGDRRunBaseline{Message: "no point"}, nil, nil) != nil || CandidateDelta(nil, nil, nil) != nil {
		t.Fatal("no baseline metrics means no delta")
	}
}

func TestCandidateDeltaReportsTopologyAcrossAModeChange(t *testing.T) {
	// The AWS recipe (1P1D, TP4) against an aggregated TP8 search Candidate (dgdr-e2e/u7a-candidates.json).
	baseline := &v1beta2.DGDRRunBaseline{
		Metrics:    &runtime.RawExtension{Raw: []byte(`{"gpu_hours":2}`)},
		Parameters: &runtime.RawExtension{Raw: []byte(`{"deployment_mode":"disagg","prefill_tp":4,"decode_tp":4,"prefill_replicas":1,"decode_replicas":1}`)},
	}
	delta := CandidateDelta(baseline, map[string]any{"deployment_mode": "agg", "tp": 8.0, "replicas": 1.0, "agg_block_size": nil}, map[string]any{"gpu_hours": 1.0})
	want := map[string]any{
		"deployment_mode":  map[string]any{"baseline": "disagg", "candidate": "agg"},
		"tp":               map[string]any{"candidate": 8.0},
		"replicas":         map[string]any{"candidate": 1.0},
		"prefill_tp":       map[string]any{"baseline": 4.0},
		"decode_tp":        map[string]any{"baseline": 4.0},
		"prefill_replicas": map[string]any{"baseline": 1.0},
		"decode_replicas":  map[string]any{"baseline": 1.0},
	}
	if got := delta["parameters"]; !reflect.DeepEqual(got, want) {
		t.Fatalf("parameters = %v\nwant         %v", got, want)
	}
}

func TestReconcileWritesEachCandidateDelta(t *testing.T) {
	f := newFixture(t)
	f.r.Baseline = &v1beta2.DGDRRunBaseline{Metrics: &runtime.RawExtension{Raw: []byte(`{"ttft_ms":500}`)}}
	f.publish(snapshotJSON(t, PhaseRunning, cand{id: "a", metrics: map[string]any{"ttft_ms": 450.0}}))
	f.mustReconcile()
	f.mustReconcile() // the first pass publishes only the baseline
	var populated bool
	for _, c := range f.w.populated {
		if c.ID == "a" {
			populated = true
			if got := c.Delta["metrics"]; !reflect.DeepEqual(got, map[string]any{"ttft_ms": -50.0}) {
				t.Fatalf("delta metrics = %v", got)
			}
		}
	}
	if !populated {
		t.Fatal("candidate a was not populated")
	}
	apply, err := buildCandidateStatusApply("ns", "c", "1", f.w.populated[0])
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := apply.Object["status"].(map[string]any)["delta"]; !ok {
		t.Fatal("the status payload has no delta")
	}
}
