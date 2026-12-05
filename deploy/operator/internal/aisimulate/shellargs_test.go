/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package aisimulate

import (
	"reflect"
	"testing"
)

func TestShellWordsExpandsEnvAndQuotes(t *testing.T) {
	words, err := shellWords("exec python3 -m dynamo.vllm \\\n  --a \"${X}\" --b '$X' --c $X;echo done", map[string]string{"X": "1 2"})
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"exec", "python3", "-m", "dynamo.vllm", "--a", "1 2", "--b", "$X", "--c", "1 2", ";", "echo", "done"}
	if !reflect.DeepEqual(words, want) {
		t.Fatalf("words = %q", words)
	}
}

func TestCommandLineFromShellScriptAndArgv(t *testing.T) {
	env := []any{map[string]any{"name": "TP", "value": "4"}, map[string]any{"name": "FROM_SECRET", "valueFrom": map[string]any{}}}
	shell := map[string]any{"command": []any{"/bin/sh", "-lc"}, "args": []any{"exec python3 -m dynamo.vllm --tensor-parallel-size \"${TP}\" --x \"$FROM_SECRET\""}, "env": env}
	words, err := commandLine(shell)
	if err != nil {
		t.Fatal(err)
	}
	flags, err := vllmFlags(words)
	if err != nil {
		t.Fatal(err)
	}
	if flags["--tensor-parallel-size"] != "4" || flags["--x"] != "" {
		t.Fatalf("flags = %v", flags)
	}
	argv := map[string]any{"command": []any{"python3", "-m", "dynamo.vllm"}, "args": []any{"--block-size=${TP}", "--enforce-eager", "--max-num-seqs", "8"}, "env": env}
	if words, err = commandLine(argv); err != nil {
		t.Fatal(err)
	}
	if flags, err = vllmFlags(words); err != nil {
		t.Fatal(err)
	}
	want := map[string]string{"--block-size": "4", "--enforce-eager": "", "--max-num-seqs": "8"}
	if !reflect.DeepEqual(flags, want) {
		t.Fatalf("flags = %v", flags)
	}
}

func TestVLLMFlagsStopsAtShellOperator(t *testing.T) {
	flags, err := vllmFlags([]string{"python3", "-m", "dynamo.vllm", "--a", "1", "&", "&", "other", "--b", "2"})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := flags["--b"]; ok || flags["--a"] != "1" {
		t.Fatalf("flags = %v", flags)
	}
}

func TestRopeFactsRenamesLegacyScaling(t *testing.T) {
	got, err := ropeFacts(`{"rope_scaling":{"type":"yarn","factor":4.0,"original_max_position_embeddings":32768},"rope_theta":1000000}`)
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 32768.0, "rope_theta": 1e6}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("rope = %v", got)
	}
	if got, err := ropeFacts(`{"max_position_embeddings":131072}`); err != nil || got != nil {
		t.Fatalf("no rope facts: %v, %v", got, err)
	}
}
