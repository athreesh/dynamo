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
)

// mainContainer returns v1alpha1 extraPodSpec.mainContainer, or the v1beta1 podTemplate
// container named main (else the only container).
func mainContainer(component map[string]any) map[string]any {
	if extra, ok := component["extraPodSpec"].(map[string]any); ok {
		if main, ok := extra["mainContainer"].(map[string]any); ok {
			return main
		}
	}
	template, _ := component["podTemplate"].(map[string]any)
	podSpec, _ := template["spec"].(map[string]any)
	containers, _ := podSpec["containers"].([]any)
	for _, c := range containers {
		if container, ok := c.(map[string]any); ok && container["name"] == "main" {
			return container
		}
	}
	if len(containers) == 1 {
		container, _ := containers[0].(map[string]any)
		return container
	}
	return nil
}

// commandLine returns the container's argv after the program, from a shell script when the
// command is a shell with -c (any flag cluster containing c), else command + args.
func commandLine(container map[string]any) ([]string, error) {
	env := map[string]string{}
	if list, ok := container["env"].([]any); ok {
		for _, e := range list {
			entry, _ := e.(map[string]any)
			name, _ := entry["name"].(string)
			if value, ok := entry["value"].(string); ok && name != "" {
				env[name] = value
			}
		}
	}
	command := stringList(container["command"])
	args := stringList(container["args"])
	if len(command) >= 2 && isShell(command[0]) && strings.HasPrefix(command[1], "-") && strings.Contains(command[1], "c") {
		script := strings.Join(append(command[2:], args...), " ")
		if len(command) == 2 && len(args) > 0 {
			script = args[0]
		}
		return shellWords(script, env)
	}
	words := append(command, args...)
	expanded := make([]string, 0, len(words))
	for _, word := range words {
		expanded = append(expanded, expand(word, env))
	}
	return expanded, nil
}

func isShell(path string) bool {
	base := path[strings.LastIndex(path, "/")+1:]
	return base == "sh" || base == "bash"
}

func stringList(value any) []string {
	list, _ := value.([]any)
	out := make([]string, 0, len(list))
	for _, v := range list {
		if s, ok := v.(string); ok {
			out = append(out, s)
		}
	}
	return out
}

// shellWords splits a POSIX shell script into words: single and double quotes, backslash
// escapes and line continuations, and ${VAR}/$VAR expansion outside single quotes.
// Operators (;, &&, |) end the argv of the vLLM command, which is the only one read.
func shellWords(script string, env map[string]string) ([]string, error) {
	var words []string
	var word strings.Builder
	inWord := false
	runes := []rune(script)
	flush := func() {
		if inWord {
			words = append(words, word.String())
			word.Reset()
			inWord = false
		}
	}
	for i := 0; i < len(runes); i++ {
		r := runes[i]
		switch {
		case r == '\\' && i+1 < len(runes):
			i++
			if runes[i] != '\n' {
				word.WriteRune(runes[i])
				inWord = true
			}
		case r == '\'':
			end := strings.IndexRune(string(runes[i+1:]), '\'')
			if end < 0 {
				return nil, errors.New("unterminated single quote in worker command")
			}
			word.WriteString(string(runes[i+1 : i+1+end]))
			i += end + 1
			inWord = true
		case r == '"':
			j := i + 1
			var quoted strings.Builder
			for ; j < len(runes) && runes[j] != '"'; j++ {
				if runes[j] == '\\' && j+1 < len(runes) && strings.ContainsRune("\"\\$`", runes[j+1]) {
					j++
				}
				quoted.WriteRune(runes[j])
			}
			if j >= len(runes) {
				return nil, errors.New("unterminated double quote in worker command")
			}
			word.WriteString(expand(quoted.String(), env))
			i = j
			inWord = true
		case r == ' ' || r == '\t' || r == '\n':
			flush()
		case r == ';' || r == '|' || r == '&':
			flush()
			words = append(words, string(r))
		case r == '$':
			j := i + 1
			if j < len(runes) && runes[j] == '{' {
				end := strings.IndexRune(string(runes[j:]), '}')
				if end < 0 {
					return nil, errors.New("unterminated ${ in worker command")
				}
				j += end + 1
			} else {
				for j < len(runes) && (runes[j] == '_' || runes[j] >= 'A' && runes[j] <= 'Z' || runes[j] >= 'a' && runes[j] <= 'z' || runes[j] >= '0' && runes[j] <= '9') {
					j++
				}
			}
			word.WriteString(expand(string(runes[i:j]), env))
			i = j - 1
			inWord = true
		default:
			word.WriteRune(r)
			inWord = true
		}
	}
	flush()
	return words, nil
}

// expand replaces ${NAME} and $NAME with env values; unknown names expand to empty, as in sh.
func expand(text string, env map[string]string) string {
	var out strings.Builder
	for i := 0; i < len(text); i++ {
		if text[i] != '$' || i+1 >= len(text) {
			out.WriteByte(text[i])
			continue
		}
		j := i + 1
		var name string
		if text[j] == '{' {
			end := strings.IndexByte(text[j:], '}')
			if end < 0 {
				out.WriteString(text[i:])
				break
			}
			name = text[j+1 : j+end]
			j += end + 1
		} else {
			k := j
			for k < len(text) && (text[k] == '_' || text[k] >= 'A' && text[k] <= 'Z' || text[k] >= 'a' && text[k] <= 'z' || text[k] >= '0' && text[k] <= '9') {
				k++
			}
			if k == j {
				out.WriteByte('$')
				continue
			}
			name = text[j:k]
			j = k
		}
		out.WriteString(env[name])
		i = j - 1
	}
	return out.String()
}

// vllmFlags returns the flags of the vLLM server command in argv: the words after the
// `dynamo.vllm` module (or a vllm serve entry point) up to a shell operator. A flag's value
// is the next word, or the text after "=". Boolean flags map to "".
func vllmFlags(argv []string) (map[string]string, error) {
	start := -1
	for i, word := range argv {
		if word == "dynamo.vllm" || strings.HasSuffix(word, "/vllm") && i+1 < len(argv) && argv[i+1] == "serve" {
			start = i + 1
			break
		}
		if word == "dynamo.sglang" || word == "dynamo.trtllm" {
			return nil, fmt.Errorf("only vLLM recipes are supported, found %s", word)
		}
	}
	if start < 0 {
		return nil, errors.New("worker command does not run dynamo.vllm")
	}
	flags := map[string]string{}
	for i := start; i < len(argv); i++ {
		word := argv[i]
		if word == ";" || word == "|" || word == "&" {
			break
		}
		if !strings.HasPrefix(word, "-") {
			continue
		}
		if name, value, ok := strings.Cut(word, "="); ok {
			flags[name] = value
			continue
		}
		if i+1 < len(argv) && !strings.HasPrefix(argv[i+1], "-") && argv[i+1] != ";" {
			flags[word] = argv[i+1]
			i++
			continue
		}
		flags[word] = ""
	}
	return flags, nil
}

// ropeFacts returns the RoPE scaling facts of a --hf-overrides JSON value, renaming the
// legacy rope_scaling form to rope_parameters and lifting a top-level rope_theta into it.
func ropeFacts(overrides string) (map[string]any, error) {
	var doc map[string]any
	if err := json.Unmarshal([]byte(overrides), &doc); err != nil {
		return nil, fmt.Errorf("--hf-overrides is not a JSON object: %w", err)
	}
	facts, _ := doc["rope_parameters"].(map[string]any)
	if facts == nil {
		facts, _ = doc["rope_scaling"].(map[string]any)
	}
	if facts == nil {
		return nil, nil
	}
	out := map[string]any{}
	for _, key := range []string{"rope_type", "factor", "original_max_position_embeddings", "rope_theta"} {
		if value, ok := facts[key]; ok {
			out[key] = value
		}
	}
	if _, ok := out["rope_type"]; !ok {
		if legacy, ok := facts["type"]; ok {
			out["rope_type"] = legacy
		}
	}
	if theta, ok := doc["rope_theta"]; ok {
		if _, set := out["rope_theta"]; !set {
			out["rope_theta"] = theta
		}
	}
	return out, nil
}
