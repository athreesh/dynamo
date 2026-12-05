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
	got := f.lastStatus().Baseline
	if got == nil || got.Name != "aws-recipe" || !rawEqual(got.Metrics, f.r.Baseline.Metrics) {
		t.Fatalf("baseline = %+v", got)
	}
	f.takeOps()
	f.mustReconcile()
	if ops := f.takeOps(); len(ops) != 0 {
		t.Fatalf("an unchanged baseline must not be rewritten, ops = %v", ops)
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
