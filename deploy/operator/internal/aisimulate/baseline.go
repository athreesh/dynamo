/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package aisimulate

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	"k8s.io/apimachinery/pkg/util/validation/field"
)

// ApplyBaseline reads spec.baseline and returns the AISimulate input that evaluates the recipe
// on the same workload: a copy of search with the recipe pinned, one trial, and strict SLA off
// so the baseline is reported even when it misses the SLA. search gains the recipe's context
// length and RoPE facts, as does the baseline, unless spec.aisim.inputOverrides sets
// engine.context_length or the rope_parameters keys. A nil baseline returns nil.
func ApplyBaseline(spec *v1beta2.NativeSearchInput, search map[string]any) (map[string]any, error) {
	if spec.Baseline == nil {
		return nil, nil
	}
	recipe, err := BaselineRecipe(spec.Baseline)
	if err != nil {
		return nil, err
	}
	if err := CheckBaselineModel(spec, recipe); err != nil {
		return nil, err
	}
	overrides, errs := InputOverrides(spec, field.NewPath("spec", "aisim", "inputOverrides"))
	if len(errs) != 0 {
		return nil, errs.ToAggregate()
	}
	engine, _ := search["engine"].(map[string]any)
	if engine == nil {
		engine = map[string]any{}
		search["engine"] = engine
	}
	overrideEngine, _ := overrides["engine"].(map[string]any)
	if _, set := overrideEngine["context_length"]; set {
		// The Request's context length wins in the baseline too, not only in the search.
		delete(recipe.Pin["engine"].(map[string]any), "context_length")
	} else if recipe.ContextLength != 0 {
		engine["context_length"] = recipe.ContextLength
	}
	if rope := baselineRope(recipe, spec.Baseline, search); rope != nil {
		output, _ := search["dgdr_run"].(map[string]any)
		if output == nil {
			output = map[string]any{}
			search["dgdr_run"] = output
		}
		output["rope_parameters"] = rope
	}

	baseline, err := deepCopyJSON(search)
	if err != nil {
		return nil, err
	}
	baseline, _ = mergePatch(baseline, recipe.Pin).(map[string]any)
	for path, value := range map[[2]string]any{
		{"optimizer", "max_trials"}:    int64(1),
		{"optimizer", "parallelism"}:   int64(1),
		{"optimization", "strict_sla"}: false,
	} {
		section, _ := baseline[path[0]].(map[string]any)
		if section == nil {
			section = map[string]any{}
			baseline[path[0]] = section
		}
		section[path[1]] = value
	}
	return baseline, nil
}

// BaselineRecipe parses spec.baseline.dgd.
func BaselineRecipe(baseline *v1beta2.BaselineSpec) (*Recipe, error) {
	if baseline.DGD == nil || len(baseline.DGD.Raw) == 0 {
		return nil, errors.New("spec.baseline.dgd is required")
	}
	var dgd map[string]any
	if err := json.Unmarshal(baseline.DGD.Raw, &dgd); err != nil {
		return nil, fmt.Errorf("spec.baseline.dgd is not a JSON object: %w", err)
	}
	recipe, err := ParseRecipe(dgd)
	if err != nil {
		return nil, fmt.Errorf("spec.baseline.dgd: %w", err)
	}
	return recipe, nil
}

// CheckBaselineModel fails when the recipe serves a different model than the one scored, so a
// mismatch is not scored as the baseline. The scored model is engine.model from
// spec.aisim.inputOverrides when set, otherwise spec.model.name. A local path in --model
// cannot be compared.
func CheckBaselineModel(spec *v1beta2.NativeSearchInput, recipe *Recipe) error {
	scored := scoredModel(spec)
	if scored == "" || recipe.Model == "" || strings.HasPrefix(recipe.Model, "/") {
		return nil
	}
	if recipe.Model != scored {
		return fmt.Errorf("spec.baseline.dgd serves --model %s, not the scored model %s", recipe.Model, scored)
	}
	return nil
}

func scoredModel(spec *v1beta2.NativeSearchInput) string {
	overrides, _ := InputOverrides(spec, field.NewPath("spec", "aisim", "inputOverrides"))
	if engine, ok := overrides["engine"].(map[string]any); ok {
		if model, set := engine["model"]; set {
			name, _ := model.(string)
			return name
		}
	}
	if spec.Model == nil {
		return ""
	}
	return spec.Model.Name
}

// baselineRope merges RoPE facts by precedence: rope_parameters the Request already put in
// dgdr_run (inputOverrides), then the recipe's, then spec.baseline.ropeTheta for a missing theta.
func baselineRope(recipe *Recipe, baseline *v1beta2.BaselineSpec, search map[string]any) map[string]any {
	output, _ := search["dgdr_run"].(map[string]any)
	requested, _ := output["rope_parameters"].(map[string]any)
	if recipe.RopeParameters == nil && requested == nil {
		return nil
	}
	rope := map[string]any{}
	for key, value := range recipe.RopeParameters {
		rope[key] = value
	}
	if _, set := rope["rope_theta"]; !set && baseline.RopeTheta != nil {
		rope["rope_theta"] = *baseline.RopeTheta
	}
	for key, value := range requested {
		rope[key] = value
	}
	return rope
}

func deepCopyJSON(value map[string]any) (map[string]any, error) {
	raw, err := json.Marshal(value)
	if err != nil {
		return nil, err
	}
	var out map[string]any
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, err
	}
	return out, nil
}
