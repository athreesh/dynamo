/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dgdrrunpublisher

import (
	"encoding/json"
	"testing"

	v1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
	"k8s.io/apimachinery/pkg/runtime"
)

const renderedConfig = `{"mode":"agg","ttft_ms":2000,"ais_perf_model":[{"tp":4,"worker_type":"aggregated"}]}`

func seededDGD(workerArgs []any, replicas int64) *unstructured.Unstructured {
	return plannerDGD(workerArgs, replicas, renderedConfig)
}

func plannerDGD(workerArgs []any, replicas int64, config string) *unstructured.Unstructured {
	return &unstructured.Unstructured{Object: map[string]any{"spec": map[string]any{"components": []any{
		map[string]any{"name": "worker", "type": "decode", "replicas": replicas, "podTemplate": map[string]any{"spec": map[string]any{
			"containers": []any{map[string]any{"name": "main", "args": workerArgs}}}}},
		map[string]any{"name": "Planner", "type": "planner", "podTemplate": map[string]any{"spec": map[string]any{
			"containers": []any{map[string]any{"name": "main", "args": []any{"--config", config}}}}}},
	}}}}
}

func plannerConfig(t *testing.T, dgd *unstructured.Unstructured) map[string]any {
	t.Helper()
	components, _, _ := unstructured.NestedSlice(dgd.Object, "spec", "components")
	containers, _, _ := unstructured.NestedSlice(components[1].(map[string]any), "podTemplate", "spec", "containers")
	args, _, _ := unstructured.NestedStringSlice(containers[0].(map[string]any), "args")
	var config map[string]any
	if err := json.Unmarshal([]byte(args[1]), &config); err != nil {
		t.Fatal(err)
	}
	return config
}

func TestStalePlannerSeedIsDroppedOnlyWhenAWorkerChanges(t *testing.T) {
	rendered := []any{"--model", "Qwen/Qwen3-32B", "--tensor-parallel-size", "4"}
	tp2 := []any{"--model", "Qwen/Qwen3-32B", "--tensor-parallel-size", "2"}
	own := &v1beta2.DynamoGraphDeploymentRun{}
	own.Spec.Planner = &v1beta2.PlannerSpec{Config: &runtime.RawExtension{Raw: []byte(`{"ais_perf_model":[]}`)}}
	for _, tc := range []struct {
		name    string
		run     *v1beta2.DynamoGraphDeploymentRun
		after   *unstructured.Unstructured
		dropped bool
	}{
		// S037: TP changed in args with the same GPU allocation.
		{"worker args changed", &v1beta2.DynamoGraphDeploymentRun{}, seededDGD(tp2, 1), true},
		{"only replicas changed", &v1beta2.DynamoGraphDeploymentRun{}, seededDGD(rendered, 3), false},
		{"Request sets its own perf model", own, seededDGD(tp2, 1), false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			dropped, err := dropStalePlannerSeed(tc.run, seededDGD(rendered, 1), tc.after)
			if err != nil {
				t.Fatal(err)
			}
			config := plannerConfig(t, tc.after)
			_, kept := config[plannerSeedKey]
			if dropped != tc.dropped || kept == tc.dropped || config["ttft_ms"] != float64(2000) {
				t.Fatalf("dropped=%v kept=%v config=%v", dropped, kept, config)
			}
		})
	}
}

// S039: an override that changes the worker and points the Planner at a mounted config, or
// supplies its own inline perf model, prepares and keeps the override's Planner config.
func TestOverriddenPlannerConfigIsKept(t *testing.T) {
	rendered := []any{"--tensor-parallel-size", "4"}
	tp2 := []any{"--tensor-parallel-size", "2"}
	own := `{"mode":"agg","ais_perf_model":[{"tp":2,"worker_type":"aggregated"}]}`
	for name, config := range map[string]string{"mounted": "/etc/planner/config.json", "own": own} {
		t.Run(name, func(t *testing.T) {
			after := plannerDGD(tp2, 1, config)
			dropped, err := dropStalePlannerSeed(&v1beta2.DynamoGraphDeploymentRun{}, seededDGD(rendered, 1), after)
			if err != nil || dropped {
				t.Fatalf("dropped=%v err=%v", dropped, err)
			}
			components, _, _ := unstructured.NestedSlice(after.Object, "spec", "components")
			containers, _, _ := unstructured.NestedSlice(components[1].(map[string]any), "podTemplate", "spec", "containers")
			args, _, _ := unstructured.NestedStringSlice(containers[0].(map[string]any), "args")
			if args[1] != config {
				t.Fatalf("config changed: %s", args[1])
			}
		})
	}
}
