/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package aisimulate

import (
	"os"
	"reflect"
	"strings"
	"testing"

	"sigs.k8s.io/yaml"
)

func loadRecipe(t *testing.T) map[string]any {
	t.Helper()
	raw, err := os.ReadFile("testdata/recipe-qwen3-32b-aws-p5.yaml")
	if err != nil {
		t.Fatal(err)
	}
	var dgd map[string]any
	if err := yaml.Unmarshal(raw, &dgd); err != nil {
		t.Fatal(err)
	}
	return dgd
}

func dig(t *testing.T, m map[string]any, path ...string) any {
	t.Helper()
	var cur any = m
	for _, key := range path {
		next, ok := cur.(map[string]any)
		if !ok {
			t.Fatalf("%v: %q is not an object", path, key)
		}
		cur = next[key]
	}
	return cur
}

func TestParseRecipeAWSQwen3Disaggregated(t *testing.T) {
	recipe, err := ParseRecipe(loadRecipe(t))
	if err != nil {
		t.Fatal(err)
	}
	if got := dig(t, recipe.Pin, "engine", "mode"); got != "disaggregated" {
		t.Fatalf("mode = %v", got)
	}
	workers := dig(t, recipe.Pin, "engine", "workers").(map[string]any)
	if v, ok := workers["aggregated"]; !ok || v != nil {
		t.Fatalf("aggregated must be deleted with null, got %v (present %v)", v, ok)
	}
	for role, prefix := range map[string]bool{"prefill": true, "decode": false} {
		parallelism := dig(t, workers, role, "parallelism")
		want := map[string]any{"preset": false, "replicas": int64(1), "tensor": int64(4), "pipeline": int64(1), "attention_data": int64(1)}
		if !reflect.DeepEqual(parallelism, want) {
			t.Fatalf("%s parallelism = %v", role, parallelism)
		}
		kv := dig(t, workers, role, "kv_cache")
		if !reflect.DeepEqual(kv, map[string]any{"block_size": int64(64), "prefix_caching": prefix}) {
			t.Fatalf("%s kv_cache = %v", role, kv)
		}
	}
	if recipe.Model != "Qwen/Qwen3-32B" {
		t.Fatalf("model = %q", recipe.Model)
	}
	if recipe.ContextLength != 131072 {
		t.Fatalf("context length = %d", recipe.ContextLength)
	}
	// Legacy rope_scaling without theta, as the recipe ships it.
	want := map[string]any{"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768.0}
	if !reflect.DeepEqual(recipe.RopeParameters, want) {
		t.Fatalf("rope = %v", recipe.RopeParameters)
	}
}

func TestParseRecipeV1beta1Aggregated(t *testing.T) {
	dgd := map[string]any{"spec": map[string]any{"components": []any{
		map[string]any{"name": "Frontend", "type": "frontend"},
		map[string]any{"name": "worker", "type": "worker", "replicas": 2.0, "podTemplate": map[string]any{"spec": map[string]any{
			"containers": []any{map[string]any{
				"name":    "main",
				"command": []any{"python3", "-m", "dynamo.vllm"},
				"args": []any{"--model", "Qwen/Qwen3-32B", "--tensor-parallel-size=2", "--max-num-seqs", "256",
					"--hf-overrides", `{"rope_parameters":{"rope_type":"yarn","factor":2,"original_max_position_embeddings":32768,"rope_theta":1000000}}`},
			}},
		}}},
	}}}
	recipe, err := ParseRecipe(dgd)
	if err != nil {
		t.Fatal(err)
	}
	if got := dig(t, recipe.Pin, "engine", "mode"); got != "aggregated" {
		t.Fatalf("mode = %v", got)
	}
	worker := dig(t, recipe.Pin, "engine", "workers", "aggregated").(map[string]any)
	if got := dig(t, worker, "parallelism", "tensor"); got != int64(2) {
		t.Fatalf("tensor = %v", got)
	}
	if got := dig(t, worker, "parallelism", "replicas"); got != int64(2) {
		t.Fatalf("replicas = %v", got)
	}
	if got := dig(t, worker, "scheduler", "max_sequences"); got != int64(256) {
		t.Fatalf("max_sequences = %v", got)
	}
	if recipe.RopeParameters["rope_theta"] != 1000000.0 {
		t.Fatalf("rope = %v", recipe.RopeParameters)
	}
	if _, ok := dig(t, recipe.Pin, "engine").(map[string]any)["context_length"]; ok {
		t.Fatal("no --max-model-len must leave context_length to the search")
	}
}

func TestParseRecipeLoneDecodeIsAggregated(t *testing.T) {
	dgd := map[string]any{"spec": map[string]any{"components": []any{
		map[string]any{"name": "Frontend", "type": "frontend"},
		map[string]any{"name": "Planner", "type": "planner"},
		map[string]any{"name": "worker", "type": "decode", "podTemplate": map[string]any{"spec": map[string]any{
			"containers": []any{map[string]any{"name": "main", "command": []any{"python3", "-m", "dynamo.vllm"},
				"args": []any{"--model", "Qwen/Qwen3-32B", "--tensor-parallel-size", "4"}}},
		}}},
	}}}
	recipe, err := ParseRecipe(dgd)
	if err != nil {
		t.Fatal(err)
	}
	if got := dig(t, recipe.Pin, "engine", "mode"); got != "aggregated" {
		t.Fatalf("mode = %v", got)
	}
	if got := dig(t, recipe.Pin, "engine", "workers", "aggregated", "parallelism", "tensor"); got != int64(4) {
		t.Fatalf("tensor = %v", got)
	}
}

func TestParseRecipeDecodeOnlyIsNotAggregated(t *testing.T) {
	decode := func(args []any, env []any) map[string]any {
		return map[string]any{"spec": map[string]any{"components": []any{
			map[string]any{"name": "Frontend", "type": "frontend"},
			map[string]any{"name": "worker", "type": "decode", "podTemplate": map[string]any{"spec": map[string]any{
				"containers": []any{map[string]any{"name": "main", "command": []any{"python3", "-m", "dynamo.vllm"},
					"args": append([]any{"--model", "m"}, args...), "env": env}},
			}}},
		}}}
	}
	for name, dgd := range map[string]map[string]any{
		"flag":   decode([]any{"--disaggregation-mode", "decode"}, nil),
		"flag =": decode([]any{"--disaggregation-mode=decode"}, nil),
		"env":    decode(nil, []any{map[string]any{"name": "DYN_VLLM_DISAGGREGATION_MODE", "value": "decode"}}),
		"configmap": func() map[string]any {
			dgd := decode(nil, nil)
			main := dig(t, dgd, "spec").(map[string]any)["components"].([]any)[1].(map[string]any)["podTemplate"].(map[string]any)["spec"].(map[string]any)["containers"].([]any)[0].(map[string]any)
			main["envFrom"] = []any{map[string]any{"configMapRef": map[string]any{"name": "vllm"}}}
			return dgd
		}(),
		"env from": decode(nil, []any{map[string]any{"name": "DYN_VLLM_DISAGGREGATION_MODE", "valueFrom": map[string]any{}}}),
		"services": {"spec": map[string]any{"services": map[string]any{"D": map[string]any{"subComponentType": "decode",
			"extraPodSpec": map[string]any{"mainContainer": map[string]any{"command": []any{"python3", "-m", "dynamo.vllm"},
				"args": []any{"--disaggregation-mode", "decode"}}}}}}},
	} {
		t.Run(name, func(t *testing.T) {
			if _, err := ParseRecipe(dgd); err == nil || !strings.Contains(err.Error(), "either one aggregated") {
				t.Fatalf("error = %v, want a rejected decode-only recipe", err)
			}
		})
	}
	if _, err := ParseRecipe(decode(nil, []any{map[string]any{"name": "DYN_VLLM_DISAGGREGATION_MODE", "value": "agg"}})); err != nil {
		t.Fatalf("an aggregated-mode lone decode worker: %v", err)
	}
	envDecode := []any{map[string]any{"name": "DYN_VLLM_DISAGGREGATION_MODE", "value": "decode"}}
	if _, err := ParseRecipe(decode([]any{"--disaggregation-mode", "agg"}, envDecode)); err != nil {
		t.Fatalf("the agg flag must win over the decode env: %v", err)
	}
	secret := decode(nil, nil)
	secretMain := dig(t, secret, "spec").(map[string]any)["components"].([]any)[1].(map[string]any)["podTemplate"].(map[string]any)["spec"].(map[string]any)["containers"].([]any)[0].(map[string]any)
	secretMain["envFrom"] = []any{
		map[string]any{"secretRef": map[string]any{"name": "hf-token-secret", "optional": true}},
		map[string]any{"configMapRef": map[string]any{"name": "other"}, "prefix": "APP_"},
	}
	if _, err := ParseRecipe(secret); err != nil {
		t.Fatalf("a generated worker with the HF token secret and an unrelated prefix: %v", err)
	}
	services := map[string]any{"spec": map[string]any{"services": map[string]any{"D": map[string]any{"subComponentType": "decode",
		"extraPodSpec": map[string]any{"mainContainer": map[string]any{"command": []any{"python3", "-m", "dynamo.vllm"}, "args": []any{"--model", "m"}}}}}}}
	if _, err := ParseRecipe(services); err != nil {
		t.Fatalf("a v1alpha1 lone decode worker: %v", err)
	}
}

func TestParseRecipeRejects(t *testing.T) {
	worker := func(script string) map[string]any {
		return map[string]any{"spec": map[string]any{"services": map[string]any{"W": map[string]any{
			"componentType": "worker",
			"extraPodSpec": map[string]any{"mainContainer": map[string]any{
				"command": []any{"/bin/sh", "-c"}, "args": []any{script},
			}},
		}}}}
	}
	disagg := func(prefill, decode string) map[string]any {
		role := func(typ, overrides string) map[string]any {
			args := []any{"--model", "m"}
			if overrides != "" {
				args = append(args, "--hf-overrides", overrides)
			}
			return map[string]any{"subComponentType": typ, "extraPodSpec": map[string]any{"mainContainer": map[string]any{
				"command": []any{"python3", "-m", "dynamo.vllm"}, "args": args}}}
		}
		return map[string]any{"spec": map[string]any{"services": map[string]any{"P": role("prefill", prefill), "D": role("decode", decode)}}}
	}
	for name, tc := range map[string]struct {
		dgd  map[string]any
		want string
	}{
		"sglang":        {worker("python3 -m dynamo.sglang --tp 4"), "only vLLM"},
		"not vllm":      {worker("sleep 10"), "does not run dynamo.vllm"},
		"bad tp":        {worker("python3 -m dynamo.vllm --tensor-parallel-size four"), "not a positive integer"},
		"unterminated":  {worker(`python3 -m dynamo.vllm --model "x`), "unterminated"},
		"no workers":    {map[string]any{"spec": map[string]any{"services": map[string]any{}}}, "no prefill"},
		"no spec shape": {map[string]any{"spec": map[string]any{}}, "neither services"},
		"prefill only":  {map[string]any{"spec": map[string]any{"services": map[string]any{"P": map[string]any{"subComponentType": "prefill", "extraPodSpec": map[string]any{"mainContainer": map[string]any{"command": []any{"python3", "-m", "dynamo.vllm"}}}}}}}, "either one aggregated"},
		"hf not json":   {worker(`python3 -m dynamo.vllm --hf-overrides '{bad'`), "not a JSON object"},
		"rope differs":  {disagg(`{"rope_scaling":{"rope_type":"yarn","factor":4}}`, `{"rope_scaling":{"rope_type":"yarn","factor":2}}`), "disagree on the RoPE"},
		"rope one side": {disagg(`{"rope_scaling":{"rope_type":"yarn","factor":4}}`, ""), "disagree on the RoPE"},
	} {
		t.Run(name, func(t *testing.T) {
			_, err := ParseRecipe(tc.dgd)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
		})
	}
}
