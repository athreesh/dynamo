/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package aisimulate

import (
	"encoding/json"
	"errors"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
)

// PlannerOutput lowers spec.planner into dgdr_run.planner: the Planner image and its config,
// with ttft_ms and itl_ms from spec.objective.sla and max_gpu_budget from
// spec.hardware.gpu.budget where the config leaves them unset. A nil planner returns nil.
func PlannerOutput(spec *v1beta2.NativeSearchInput, image string) (map[string]any, error) {
	if spec.Planner == nil {
		return nil, nil
	}
	config := map[string]any{}
	if raw := spec.Planner.Config; raw != nil && len(raw.Raw) > 0 {
		if err := json.Unmarshal(raw.Raw, &config); err != nil || config == nil {
			return nil, errors.New("spec.planner.config must be a JSON object")
		}
	}
	setDefault := func(key string, value any) {
		if _, set := config[key]; !set {
			config[key] = value
		}
	}
	if spec.Objective != nil && spec.Objective.SLA != nil {
		if spec.Objective.SLA.TTFTMs != nil {
			setDefault("ttft_ms", *spec.Objective.SLA.TTFTMs)
		}
		if spec.Objective.SLA.ITLMs != nil {
			setDefault("itl_ms", *spec.Objective.SLA.ITLMs)
		}
	}
	if spec.Hardware != nil && spec.Hardware.GPU != nil && spec.Hardware.GPU.Budget != nil {
		setDefault("max_gpu_budget", int64(*spec.Hardware.GPU.Budget))
	}
	return map[string]any{"image": image, "config": config}, nil
}
