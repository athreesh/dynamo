/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package dgdrrunpublisher

import (
	"encoding/json"
	"fmt"
	"reflect"

	v1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"k8s.io/apimachinery/pkg/apis/meta/v1/unstructured"
)

// plannerSeedKey is the PlannerConfig field that carries a perf model.
const plannerSeedKey = "ais_perf_model"

// dropStalePlannerSeed removes the perf model the renderer seeded into each Planner's inline
// config when the Request's DGD override changed a worker component other than its replica
// count. The seed was simulated for the rendered worker (its parallelism, engine limits and
// block size); after an override it may describe another engine. A perf model the Request set
// itself is kept. Reports whether a seed was dropped.
func dropStalePlannerSeed(run *v1beta2.DynamoGraphDeploymentRun, before, after *unstructured.Unstructured) (bool, error) {
	if requestSetsPerfModel(run) || !workersChanged(before, after) {
		return false, nil
	}
	components, _, err := unstructured.NestedSlice(after.Object, "spec", "components")
	if err != nil {
		return false, err
	}
	dropped := false
	for i, c := range components {
		component, ok := c.(map[string]any)
		if !ok || component["type"] != "planner" {
			continue
		}
		containers, _, _ := unstructured.NestedSlice(component, "podTemplate", "spec", "containers")
		for j, k := range containers {
			container, ok := k.(map[string]any)
			if !ok {
				continue
			}
			args, _, _ := unstructured.NestedStringSlice(container, "args")
			for a := 0; a+1 < len(args); a++ {
				if args[a] != "--config" {
					continue
				}
				var config map[string]any
				if err := json.Unmarshal([]byte(args[a+1]), &config); err != nil {
					return false, fmt.Errorf("decode Planner config: %w", err)
				}
				if _, ok := config[plannerSeedKey]; !ok {
					continue
				}
				delete(config, plannerSeedKey)
				encoded, err := json.Marshal(config)
				if err != nil {
					return false, err
				}
				args[a+1] = string(encoded)
				dropped = true
			}
			if err := unstructured.SetNestedStringSlice(container, args, "args"); err != nil {
				return false, err
			}
			containers[j] = container
		}
		if err := unstructured.SetNestedSlice(component, containers, "podTemplate", "spec", "containers"); err != nil {
			return false, err
		}
		components[i] = component
	}
	if !dropped {
		return false, nil
	}
	return true, unstructured.SetNestedSlice(after.Object, components, "spec", "components")
}

func requestSetsPerfModel(run *v1beta2.DynamoGraphDeploymentRun) bool {
	planner := run.Spec.Planner
	if planner == nil || planner.Config == nil {
		return false
	}
	var config map[string]any
	if json.Unmarshal(planner.Config.Raw, &config) != nil {
		return false
	}
	_, ok := config[plannerSeedKey]
	return ok
}

// workersChanged reports whether any non-Planner, non-Frontend component differs, ignoring replicas.
func workersChanged(before, after *unstructured.Unstructured) bool {
	workers := func(dgd *unstructured.Unstructured) map[string]any {
		out := map[string]any{}
		components, _, _ := unstructured.NestedSlice(dgd.Object, "spec", "components")
		for _, c := range components {
			component, ok := c.(map[string]any)
			if !ok || component["type"] == "planner" || component["type"] == "frontend" {
				continue
			}
			copied := make(map[string]any, len(component))
			for k, v := range component {
				if k != "replicas" {
					copied[k] = v
				}
			}
			out[fmt.Sprint(component["name"])] = copied
		}
		return out
	}
	return !reflect.DeepEqual(workers(before), workers(after))
}
