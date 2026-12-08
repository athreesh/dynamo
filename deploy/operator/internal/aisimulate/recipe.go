/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package aisimulate

import (
	"errors"
	"fmt"
	"reflect"
	"sort"
	"strconv"
	"strings"
)

// Recipe is what a recipe DGD fixes about a vLLM deployment, read from its workers.
type Recipe struct {
	// Pin is a JSON merge patch for the AISimulate input that evaluates exactly the
	// recipe's engine shape: mode, per-role parallelism, replicas, KV cache and scheduler.
	Pin map[string]any
	// ContextLength is the recipe's --max-model-len, 0 when unset.
	ContextLength int64
	// RopeParameters are the RoPE facts from --hf-overrides in rope_parameters form
	// (legacy rope_scaling is renamed), nil when the recipe has none.
	RopeParameters map[string]any
	// Model is the workers' --model, empty when unset.
	Model string
}

var recipeRoles = map[string]string{"prefill": "prefill", "decode": "decode", "worker": "aggregated"}

// ParseRecipe reads a vLLM recipe DGD: nvidia.com/v1alpha1 spec.services or nvidia.com/v1beta1
// spec.components, as the full object or only its spec. Worker arguments may be a shell
// script (command sh -c); ${VAR} and $VAR are expanded from the container's literal env.
func ParseRecipe(dgd map[string]any) (*Recipe, error) {
	spec, _ := dgd["spec"].(map[string]any)
	if spec == nil {
		spec = dgd
	}
	workers, err := recipeWorkers(spec)
	if err != nil {
		return nil, err
	}
	if len(workers) == 0 {
		return nil, errors.New("recipe has no prefill, decode or worker component")
	}
	recipe := &Recipe{}
	engineWorkers := map[string]any{}
	roles := map[string]bool{}
	for i, w := range workers {
		if roles[w.role] {
			return nil, fmt.Errorf("recipe has more than one %s worker", w.role)
		}
		roles[w.role] = true
		settings, err := w.settings()
		if err != nil {
			return nil, fmt.Errorf("recipe component %q: %w", w.name, err)
		}
		if settings.contextLength != 0 {
			if recipe.ContextLength != 0 && recipe.ContextLength != settings.contextLength {
				return nil, fmt.Errorf("recipe workers disagree on --max-model-len (%d, %d)", recipe.ContextLength, settings.contextLength)
			}
			recipe.ContextLength = settings.contextLength
		}
		if settings.model != "" {
			if recipe.Model != "" && recipe.Model != settings.model {
				return nil, fmt.Errorf("recipe workers disagree on --model (%s, %s)", recipe.Model, settings.model)
			}
			recipe.Model = settings.model
		}
		// Every worker must apply the same RoPE, or the scored context window is ambiguous.
		if i > 0 && !reflect.DeepEqual(recipe.RopeParameters, settings.rope) {
			return nil, fmt.Errorf("recipe workers %q and %q disagree on the RoPE scaling in --hf-overrides", workers[0].name, w.name)
		}
		recipe.RopeParameters = settings.rope
		engineWorkers[w.role] = settings.worker
	}
	mode := "aggregated"
	switch {
	case roles["prefill"] && roles["decode"] && !roles["aggregated"]:
		mode = "disaggregated"
	case roles["aggregated"] && !roles["prefill"] && !roles["decode"]:
	default:
		return nil, errors.New("recipe must have either one aggregated worker or one prefill and one decode worker")
	}
	for _, role := range []string{"aggregated", "prefill", "decode"} {
		if !roles[role] {
			engineWorkers[role] = nil // delete the lowered default worker
		}
	}
	engine := map[string]any{"mode": mode, "backend": "vllm", "workers": engineWorkers}
	if recipe.ContextLength != 0 {
		engine["context_length"] = recipe.ContextLength
	}
	recipe.Pin = map[string]any{"engine": engine}
	return recipe, nil
}

type recipeWorker struct {
	name      string
	role      string
	replicas  int64
	container map[string]any
}

func recipeWorkers(spec map[string]any) ([]recipeWorker, error) {
	var out []recipeWorker
	add := func(name string, component map[string]any, typ string) error {
		role, ok := recipeRoles[typ]
		if !ok {
			return nil
		}
		replicas := int64(1)
		if r, ok := component["replicas"]; ok {
			n, ok := asInt(r)
			if !ok || n < 1 {
				return fmt.Errorf("recipe component %q: replicas must be a positive integer", name)
			}
			replicas = n
		}
		container := mainContainer(component)
		if container == nil {
			return fmt.Errorf("recipe component %q has no main container", name)
		}
		out = append(out, recipeWorker{name: name, role: role, replicas: replicas, container: container})
		return nil
	}
	if services, ok := spec["services"].(map[string]any); ok {
		names := make([]string, 0, len(services))
		for name := range services {
			names = append(names, name)
		}
		sort.Strings(names)
		for _, name := range names {
			service, _ := services[name].(map[string]any)
			if service == nil {
				continue
			}
			typ, _ := service["subComponentType"].(string)
			if typ == "" {
				typ, _ = service["componentType"].(string)
			}
			if err := add(name, service, typ); err != nil {
				return nil, err
			}
		}
		return loneDecodeAsAggregated(out), nil
	}
	components, ok := spec["components"].([]any)
	if !ok {
		return nil, errors.New("recipe spec has neither services (v1alpha1) nor components (v1beta1)")
	}
	for i, c := range components {
		component, _ := c.(map[string]any)
		if component == nil {
			continue
		}
		name, _ := component["name"].(string)
		if name == "" {
			name = strconv.Itoa(i)
		}
		typ, _ := component["subComponentType"].(string)
		if typ == "" {
			typ, _ = component["type"].(string)
		}
		if err := add(name, component, typ); err != nil {
			return nil, err
		}
	}
	return loneDecodeAsAggregated(out), nil
}

// loneDecodeAsAggregated: a lone decode worker that does not run vLLM's decode-only mode
// serves whole requests. The DGDs DGDR generates for aggregated Candidates type their worker
// decode, and a running one is a re-fit baseline.
func loneDecodeAsAggregated(out []recipeWorker) []recipeWorker {
	if len(out) == 1 && out[0].role == "decode" && !decodeOnly(out[0].container) {
		out[0].role = "aggregated"
	}
	return out
}

// decodeOnly reports whether a worker runs vLLM's decode-only mode: --disaggregation-mode
// decode, or, without that flag, DYN_VLLM_DISAGGREGATION_MODE=decode (or set from a source not
// visible here). The flag wins, as in the vLLM worker's parser. A command that cannot be read
// counts as decode-only; settings() reports its error.
func decodeOnly(container map[string]any) bool {
	args, err := commandLine(container)
	if err != nil {
		return true
	}
	flags, err := vllmFlags(args)
	if err != nil {
		return true
	}
	if mode, ok := flags["--disaggregation-mode"]; ok {
		return mode == "decode"
	}
	if list, ok := container["env"].([]any); ok {
		for _, e := range list {
			entry, _ := e.(map[string]any)
			if entry["name"] == "DYN_VLLM_DISAGGREGATION_MODE" {
				value, ok := entry["value"].(string)
				return !ok || value == "decode"
			}
		}
	}
	// A ConfigMap in envFrom may set the mode unseen. Secret refs hold credentials (every
	// DGDR worker has the optional hf-token-secret) and are not read as engine settings.
	sources, _ := container["envFrom"].([]any)
	for _, s := range sources {
		source, _ := s.(map[string]any)
		prefix, _ := source["prefix"].(string)
		if source["configMapRef"] != nil && strings.HasPrefix("DYN_VLLM_DISAGGREGATION_MODE", prefix) {
			return true
		}
	}
	return false
}

type workerSettings struct {
	model         string
	worker        map[string]any
	contextLength int64
	rope          map[string]any
}

// settings reads the engine flags of one worker. Unset flags are left to the search defaults,
// except prefix caching, which follows vLLM's default (on) so the baseline matches what runs.
func (w recipeWorker) settings() (workerSettings, error) {
	args, err := commandLine(w.container)
	if err != nil {
		return workerSettings{}, err
	}
	flags, err := vllmFlags(args)
	if err != nil {
		return workerSettings{}, err
	}
	parallelism := map[string]any{"preset": false, "replicas": w.replicas, "tensor": int64(1), "pipeline": int64(1), "attention_data": int64(1)}
	kvCache := map[string]any{"prefix_caching": true}
	scheduler := map[string]any{}
	out := workerSettings{}
	intFlags := []struct {
		names  []string
		target map[string]any
		key    string
	}{
		{[]string{"--tensor-parallel-size", "-tp"}, parallelism, "tensor"},
		{[]string{"--pipeline-parallel-size", "-pp"}, parallelism, "pipeline"},
		{[]string{"--data-parallel-size", "-dp"}, parallelism, "attention_data"},
		{[]string{"--block-size"}, kvCache, "block_size"},
		{[]string{"--max-num-seqs"}, scheduler, "max_sequences"},
		{[]string{"--max-num-batched-tokens"}, scheduler, "max_batched_tokens"},
	}
	for _, f := range intFlags {
		for _, name := range f.names {
			if value, ok := flags[name]; ok {
				n, err := strconv.ParseInt(value, 10, 64)
				if err != nil || n < 1 {
					return workerSettings{}, fmt.Errorf("%s %q is not a positive integer", name, value)
				}
				f.target[f.key] = n
			}
		}
	}
	if _, ok := flags["--no-enable-prefix-caching"]; ok {
		kvCache["prefix_caching"] = false
	}
	if value, ok := flags["--max-model-len"]; ok {
		n, err := strconv.ParseInt(value, 10, 64)
		if err != nil || n < 1 {
			return workerSettings{}, fmt.Errorf("--max-model-len %q is not a positive integer", value)
		}
		out.contextLength = n
	}
	out.model = flags["--model"]
	if value, ok := flags["--hf-overrides"]; ok {
		if out.rope, err = ropeFacts(value); err != nil {
			return workerSettings{}, err
		}
	}
	worker := map[string]any{"parallelism": parallelism, "kv_cache": kvCache}
	if len(scheduler) > 0 {
		worker["scheduler"] = scheduler
	}
	out.worker = worker
	return out, nil
}

func asInt(value any) (int64, bool) {
	switch v := value.(type) {
	case int64:
		return v, true
	case float64:
		if v == float64(int64(v)) {
			return int64(v), true
		}
	}
	return 0, false
}
