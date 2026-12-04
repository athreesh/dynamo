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

func TestValidateAISimSpecReservesClusterProfile(t *testing.T) {
	spec := &nvidiacomv1beta2.AISimSpec{InputOverrides: &runtime.RawExtension{
		Raw: []byte(`{"dgdr_run":{"cluster_profile":{"all":{}}}}`),
	}}

	errs := validateAISimSpec(spec, field.NewPath("spec", "aisim"))

	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "[dgdr_run][cluster_profile]: Forbidden") {
		t.Fatalf("errors = %v, want cluster_profile reserved", errs)
	}
}
