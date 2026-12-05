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
	"k8s.io/utils/ptr"
)

func TestValidateNativeSearchInputBaseline(t *testing.T) {
	worker := func(module string) *runtime.RawExtension {
		return &runtime.RawExtension{Raw: []byte(`{"spec":{"services":{"W":{"componentType":"worker",` +
			`"extraPodSpec":{"mainContainer":{"command":["python3","-m","` + module + `"]}}}}}}`)}
	}
	for name, tc := range map[string]struct {
		baseline *nvidiacomv1beta2.BaselineSpec
		want     []string
	}{
		"vllm recipe":    {&nvidiacomv1beta2.BaselineSpec{DGD: worker("dynamo.vllm"), RopeTheta: ptr.To(1e6)}, nil},
		"sglang recipe":  {&nvidiacomv1beta2.BaselineSpec{DGD: worker("dynamo.sglang")}, []string{"spec.baseline.dgd", "only vLLM"}},
		"theta zero":     {&nvidiacomv1beta2.BaselineSpec{DGD: worker("dynamo.vllm"), RopeTheta: ptr.To(0.0)}, []string{"spec.baseline.ropeTheta"}},
		"dgd not object": {&nvidiacomv1beta2.BaselineSpec{DGD: &runtime.RawExtension{Raw: []byte(`[]`)}}, []string{"not a JSON object"}},
	} {
		t.Run(name, func(t *testing.T) {
			v := &sharedValidation{}
			errs := v.validateNativeSearchInput(&nvidiacomv1beta2.NativeSearchInput{Baseline: tc.baseline}, field.NewPath("spec"), false)
			if tc.want == nil {
				if len(errs) != 0 {
					t.Fatalf("errors = %v", errs)
				}
				return
			}
			if len(errs) != 1 {
				t.Fatalf("errors = %v, want one", errs)
			}
			for _, want := range tc.want {
				if !strings.Contains(errs[0].Error(), want) {
					t.Fatalf("error %q does not contain %q", errs[0].Error(), want)
				}
			}
		})
	}
}
