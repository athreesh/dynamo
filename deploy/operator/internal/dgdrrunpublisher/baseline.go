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

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"k8s.io/apimachinery/pkg/runtime"
)

// BaselineExitCodeSuffix names the file beside the baseline directory that holds the baseline
// evaluation's nonzero exit status, written by the init container's wrapper so a failed
// evaluation does not fail the Run.
const BaselineExitCodeSuffix = ".exit-code"

// LoadBaseline reads the recipe baseline's evaluation from the snapshot the baseline init
// container wrote to dir before this container started. A missing, invalid or empty snapshot
// becomes a Message, so the search still publishes without a baseline.
func LoadBaseline(dir string) *v1beta2.DGDRRunBaseline {
	data, err := os.ReadFile(SnapshotPath(dir))
	if err != nil {
		if code, readErr := os.ReadFile(filepath.Clean(dir) + BaselineExitCodeSuffix); readErr == nil {
			return &v1beta2.DGDRRunBaseline{Message: boundDiagnostic("baseline evaluation exited with status " +
				strings.TrimSpace(string(code)) + " and produced no snapshot; see the baseline container log")}
		}
		return &v1beta2.DGDRRunBaseline{Message: boundDiagnostic("baseline produced no snapshot: " + err.Error())}
	}
	snap, err := ParseSnapshot(data)
	if err != nil {
		return &v1beta2.DGDRRunBaseline{Message: boundDiagnostic("baseline snapshot is invalid: " + err.Error())}
	}
	for _, candidate := range snap.Candidates {
		if len(candidate.Metrics) == 0 {
			continue
		}
		parameters, err := json.Marshal(candidate.Parameters)
		if err != nil {
			break
		}
		metrics, err := json.Marshal(candidate.Metrics)
		if err != nil {
			break
		}
		return &v1beta2.DGDRRunBaseline{Parameters: &runtime.RawExtension{Raw: parameters}, Metrics: &runtime.RawExtension{Raw: metrics}}
	}
	message := "baseline evaluation produced no point"
	if snap.Run.Error != "" {
		message += ": " + snap.Run.Error
	}
	return &v1beta2.DGDRRunBaseline{Message: boundDiagnostic(message)}
}

// withBaselineName returns the loaded baseline labeled with the run's spec.baseline.name.
func withBaselineName(baseline *v1beta2.DGDRRunBaseline, run *v1beta2.DynamoGraphDeploymentRun) *v1beta2.DGDRRunBaseline {
	if baseline == nil {
		return nil
	}
	out := baseline.DeepCopy()
	if run.Spec.Baseline != nil {
		out.Name = run.Spec.Baseline.Name
	}
	return out
}

// baselineEqual compares by decoded JSON: the API may re-encode the raw documents.
func baselineEqual(left, right *v1beta2.DGDRRunBaseline) bool {
	if left == nil || right == nil {
		return left == right
	}
	return left.Name == right.Name && left.Message == right.Message &&
		rawEqual(left.Parameters, right.Parameters) && rawEqual(left.Metrics, right.Metrics)
}

func rawEqual(left, right *runtime.RawExtension) bool {
	decode := func(raw *runtime.RawExtension) any {
		if raw == nil || len(raw.Raw) == 0 {
			return nil
		}
		var out any
		if json.Unmarshal(raw.Raw, &out) != nil {
			return string(raw.Raw)
		}
		return out
	}
	return reflect.DeepEqual(decode(left), decode(right))
}
