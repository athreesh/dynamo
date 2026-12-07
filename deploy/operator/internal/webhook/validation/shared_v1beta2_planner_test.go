/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package validation

import (
	"strings"
	"testing"

	nvidiacomv1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

func TestValidateAISimSpecReservesPlanner(t *testing.T) {
	spec := &nvidiacomv1beta2.AISimSpec{InputOverrides: &runtime.RawExtension{
		Raw: []byte(`{"dgdr_run":{"planner":{"image":"x"}}}`),
	}}
	errs := validateAISimSpec(spec, field.NewPath("spec", "aisim"))
	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "[dgdr_run][planner]: Forbidden") {
		t.Fatalf("errors = %v, want planner reserved", errs)
	}
}

func TestValidateNativeSearchInputRejectsANonObjectPlannerConfig(t *testing.T) {
	spec := &nvidiacomv1beta2.NativeSearchInput{Planner: &nvidiacomv1beta2.PlannerSpec{Config: &runtime.RawExtension{Raw: []byte(`[1]`)}}}
	errs := (&sharedValidation{}).validateNativeSearchInput(spec, field.NewPath("spec"), false)
	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "spec.planner.config") {
		t.Fatalf("errors = %v", errs)
	}
}
