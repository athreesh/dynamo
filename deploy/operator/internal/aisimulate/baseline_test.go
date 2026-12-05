/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package aisimulate

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"k8s.io/apimachinery/pkg/runtime"
)

func baselineSpec(t *testing.T, overrides map[string]any, theta *float64) *v1beta2.NativeSearchInput {
	t.Helper()
	raw, err := json.Marshal(loadRecipe(t))
	if err != nil {
		t.Fatal(err)
	}
	spec := &v1beta2.NativeSearchInput{Baseline: &v1beta2.BaselineSpec{DGD: &runtime.RawExtension{Raw: raw}, RopeTheta: theta}}
	if overrides != nil {
		o, _ := json.Marshal(overrides)
		spec.AISim = &v1beta2.AISimSpec{InputOverrides: &runtime.RawExtension{Raw: o}}
	}
	return spec
}

func TestApplyBaselinePinsRecipeAndSharesFacts(t *testing.T) {
	theta := 1e6
	spec := baselineSpec(t, nil, &theta)
	search := map[string]any{
		"engine":    map[string]any{"mode": "aggregated", "context_length": int64(40960), "workers": map[string]any{"aggregated": map[string]any{"parallelism": map[string]any{"preset": true}}}},
		"optimizer": map[string]any{"max_trials": int64(320), "parallelism": int64(8)},
		"dgdr_run":  map[string]any{"name": "r"},
	}
	baseline, err := ApplyBaseline(spec, search)
	if err != nil {
		t.Fatal(err)
	}
	wantRope := map[string]any{"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768.0, "rope_theta": 1e6}
	for name, input := range map[string]map[string]any{"search": search, "baseline": baseline} {
		if got := dig(t, input, "engine", "context_length"); got != int64(131072) && got != 131072.0 {
			t.Fatalf("%s context_length = %v", name, got)
		}
		if got := dig(t, input, "dgdr_run", "rope_parameters"); !reflect.DeepEqual(got, wantRope) {
			t.Fatalf("%s rope = %v", name, got)
		}
	}
	if got := dig(t, search, "engine", "mode"); got != "aggregated" {
		t.Fatalf("search must stay unpinned, mode = %v", got)
	}
	if got := dig(t, baseline, "engine", "mode"); got != "disaggregated" {
		t.Fatalf("baseline mode = %v", got)
	}
	if _, ok := dig(t, baseline, "engine", "workers").(map[string]any)["aggregated"]; ok {
		t.Fatal("baseline keeps the lowered aggregated worker")
	}
	if got := dig(t, baseline, "optimizer", "max_trials"); got != int64(1) {
		t.Fatalf("max_trials = %v", got)
	}
	if got := dig(t, baseline, "optimization", "strict_sla"); got != false {
		t.Fatalf("strict_sla = %v", got)
	}
}

func TestApplyBaselineRequestOverridesWin(t *testing.T) {
	theta := 5e5
	spec := baselineSpec(t, map[string]any{
		"engine":   map[string]any{"context_length": 65536},
		"dgdr_run": map[string]any{"rope_parameters": map[string]any{"rope_theta": 1e6}},
	}, &theta)
	search := map[string]any{
		"engine":   map[string]any{"context_length": 65536.0},
		"dgdr_run": map[string]any{"rope_parameters": map[string]any{"rope_theta": 1e6}},
	}
	baseline, err := ApplyBaseline(spec, search)
	if err != nil {
		t.Fatal(err)
	}
	for name, input := range map[string]map[string]any{"search": search, "baseline": baseline} {
		if got := dig(t, input, "engine", "context_length"); got != 65536.0 {
			t.Fatalf("%s context_length = %v, want the override", name, got)
		}
	}
	if got := dig(t, search, "dgdr_run", "rope_parameters", "rope_theta"); got != 1e6 {
		t.Fatalf("rope_theta = %v, want the override over ropeTheta", got)
	}
	if got := dig(t, search, "dgdr_run", "rope_parameters", "rope_type"); got != "yarn" {
		t.Fatalf("recipe facts must fill the rest, rope_type = %v", got)
	}
}

func TestApplyBaselineRejectsAnotherModel(t *testing.T) {
	spec := baselineSpec(t, nil, nil)
	spec.Model = &v1beta2.ModelSpec{Name: "Qwen/Qwen3-8B"}
	if _, err := ApplyBaseline(spec, map[string]any{}); err == nil || !strings.Contains(err.Error(), "not the scored model Qwen/Qwen3-8B") {
		t.Fatalf("err = %v", err)
	}
	spec.Model.Name = "Qwen/Qwen3-32B"
	if _, err := ApplyBaseline(spec, map[string]any{}); err != nil {
		t.Fatal(err)
	}
	// inputOverrides engine.model is what is scored, so it must match the recipe too.
	replaced := baselineSpec(t, map[string]any{"engine": map[string]any{"model": "Qwen/Qwen3-8B"}}, nil)
	replaced.Model = &v1beta2.ModelSpec{Name: "Qwen/Qwen3-32B"}
	if err := CheckBaselineModel(replaced, &Recipe{Model: "Qwen/Qwen3-32B"}); err == nil || !strings.Contains(err.Error(), "Qwen/Qwen3-8B") {
		t.Fatalf("err = %v, want the overridden model rejected", err)
	}
	if err := CheckBaselineModel(replaced, &Recipe{Model: "Qwen/Qwen3-8B"}); err != nil {
		t.Fatalf("the overridden model matches: %v", err)
	}
}
