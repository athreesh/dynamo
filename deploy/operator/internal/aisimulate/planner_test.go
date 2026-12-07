/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package aisimulate

import (
	"reflect"
	"testing"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"
)

func TestPlannerOutputFillsSLAAndBudgetUnlessSet(t *testing.T) {
	spec := &v1beta2.NativeSearchInput{
		Planner:   &v1beta2.PlannerSpec{Config: &runtime.RawExtension{Raw: []byte(`{"itl_ms":20,"enable_load_scaling":true}`)}},
		Objective: &v1beta2.ObjectiveSpec{SLA: &v1beta2.ObjectiveSLASpec{TTFTMs: ptr.To(2000.0), ITLMs: ptr.To(25.0)}},
		Hardware:  &v1beta2.HardwareSpec{GPU: &v1beta2.GPUHardwareSpec{Budget: ptr.To[int32](16)}},
	}
	got, err := PlannerOutput(spec, "example.com/dynamo-planner:1.7.0")
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{"image": "example.com/dynamo-planner:1.7.0", "config": map[string]any{
		"ttft_ms": 2000.0, "itl_ms": 20.0, "max_gpu_budget": int64(16), "enable_load_scaling": true,
	}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("planner = %v\nwant      %v", got, want)
	}
}

func TestPlannerOutput(t *testing.T) {
	if got, err := PlannerOutput(&v1beta2.NativeSearchInput{}, "img"); got != nil || err != nil {
		t.Fatalf("no planner: %v, %v", got, err)
	}
	empty, err := PlannerOutput(&v1beta2.NativeSearchInput{Planner: &v1beta2.PlannerSpec{}}, "img")
	if err != nil || !reflect.DeepEqual(empty, map[string]any{"image": "img", "config": map[string]any{}}) {
		t.Fatalf("empty planner: %v, %v", empty, err)
	}
	for _, raw := range []string{`[]`, `"x"`, `null`, `{bad`} {
		spec := &v1beta2.NativeSearchInput{Planner: &v1beta2.PlannerSpec{Config: &runtime.RawExtension{Raw: []byte(raw)}}}
		if _, err := PlannerOutput(spec, "img"); err == nil {
			t.Fatalf("config %s must be rejected", raw)
		}
	}
}
