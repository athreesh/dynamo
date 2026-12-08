/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"encoding/json"
	"strings"
	"testing"

	nvidiacomv1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	corev1 "k8s.io/api/core/v1"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client/fake"
)

func argCheckSpec(t *testing.T, image string) map[string]any {
	t.Helper()
	var spec map[string]any
	raw := `{"components":[
		{"name":"Frontend","podTemplate":{"spec":{"containers":[{"name":"main","image":"` + image + `","command":["python3"],"args":["-m","dynamo.frontend"]}]}}},
		{"name":"VllmDecodeWorker","podTemplate":{"spec":{"containers":[{"name":"main","image":"` + image + `","command":["python3","-m","dynamo.vllm"],"args":["--model","Qwen/Qwen3-32B","-tp","4"]}]}}},
		{"name":"sg","podTemplate":{"spec":{"containers":[{"name":"main","image":"` + image + `","command":["python3","-m","dynamo.sglang"]}]}}}]}`
	if err := json.Unmarshal([]byte(raw), &spec); err != nil {
		t.Fatal(err)
	}
	return spec
}

func TestArgCheckContainersParseOnlyVLLMWorkers(t *testing.T) {
	containers, unsupported := argCheckContainers(argCheckSpec(t, "nvcr.io/vllm:1"))
	if len(containers) != 1 || containers[0].Name != "vllmdecodeworker" ||
		strings.Join(containers[0].Args, " ") != "--model Qwen/Qwen3-32B -tp 4" || containers[0].Resources.Limits.Cpu().String() != "2" {
		t.Fatalf("containers = %+v", containers)
	}
	if strings.Join(unsupported, ",") != "sg (dynamo.sglang)" {
		t.Fatalf("unsupported = %v", unsupported)
	}
}

func TestArgCheckRunsOnePodAndReadsItsResult(t *testing.T) {
	scheme := runtime.NewScheme()
	_ = corev1.AddToScheme(scheme)
	_ = nvidiacomv1beta2.AddToScheme(scheme)
	candidate := &nvidiacomv1beta2.DynamoGraphDeploymentCandidate{ObjectMeta: metav1.ObjectMeta{Name: "c", Namespace: "dgdr", UID: "u1"}}
	pull := &corev1.Secret{ObjectMeta: metav1.ObjectMeta{Name: "ngc", Namespace: "dgdr"}, Type: corev1.SecretTypeDockerConfigJson}
	c := fake.NewClientBuilder().WithScheme(scheme).WithObjects(candidate, pull).Build()
	r := &DynamoGraphDeploymentCandidatePreflightReconciler{Client: c, APIReader: c}
	pinned := "nvcr.io/vllm:1@sha256:" + strings.Repeat("a", 64)
	ctx := context.Background()
	if got, _ := r.argCheck(ctx, candidate, argCheckSpec(t, "nvcr.io/vllm:1")); got != nil {
		t.Fatalf("disabled check returned %+v", got)
	}
	r.ArgumentCheckImages = []string{pinned}
	// Another repository or tag on the same registry is never run, and creates no pod.
	for _, image := range []string{"nvcr.io/other:1", "nvcr.io/vllm:2", "evil.example/vllm:1"} {
		if got, _ := r.argCheck(ctx, candidate, argCheckSpec(t, image)); !strings.Contains(strings.Join(got.undecided, ";"), "not run") {
			t.Fatalf("unapproved image %s: %+v", image, got)
		}
	}
	if pods := (&corev1.PodList{}); c.List(ctx, pods) != nil || len(pods.Items) != 0 {
		t.Fatalf("unapproved images created pods: %+v", pods.Items)
	}
	got, err := r.argCheck(ctx, candidate, argCheckSpec(t, "nvcr.io/vllm:1"))
	if err != nil || !strings.Contains(strings.Join(got.undecided, ";"), "check pod started") {
		t.Fatalf("first call: %+v, %v", got, err)
	}
	pod := &corev1.Pod{}
	if err := c.Get(ctx, types.NamespacedName{Namespace: "dgdr", Name: "dgdc-args-u1"}, pod); err != nil {
		t.Fatal(err)
	}
	if len(pod.OwnerReferences) != 1 || len(pod.Spec.ImagePullSecrets) != 1 || *pod.Spec.AutomountServiceAccountToken ||
		pod.Spec.Containers[0].Image != pinned {
		t.Fatalf("pod = %+v", pod.Spec)
	}
	setState := func(phase corev1.PodPhase, state corev1.ContainerState) *dgdcArgCheck {
		t.Helper()
		pod.Status = corev1.PodStatus{Phase: phase, ContainerStatuses: []corev1.ContainerStatus{{Name: "vllmdecodeworker", State: state}}}
		if err := c.Status().Update(ctx, pod); err != nil {
			t.Fatal(err)
		}
		got, err := r.argCheck(ctx, candidate, argCheckSpec(t, "nvcr.io/vllm:1"))
		if err != nil {
			t.Fatal(err)
		}
		return got
	}
	got = setState(corev1.PodPending, corev1.ContainerState{Waiting: &corev1.ContainerStateWaiting{Reason: "ImagePullBackOff"}})
	if len(got.invalid) != 0 || !strings.Contains(strings.Join(got.undecided, ";"), "vllmdecodeworker: ImagePullBackOff") {
		t.Fatalf("pending: %+v", got)
	}
	got = setState(corev1.PodFailed, corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 2,
		Message: "python3 -m dynamo.vllm: error: unrecognized arguments: --bogus"}})
	if strings.Join(got.invalid, ";") != "vllmdecodeworker: python3 -m dynamo.vllm: error: unrecognized arguments: --bogus" {
		t.Fatalf("invalid: %+v", got)
	}
	condition, _ := dgdcPreflight(argCheckSpec(t, "nvcr.io/vllm:1"), nil, dgdcPreflightFacts{
		exists: func(string, string) (bool, error) { return true, nil }, argCheck: got})
	if condition.Reason != dgdcPreflightReasonEngineArgs || !strings.Contains(condition.Message, "--bogus") ||
		strings.HasSuffix(condition.Message, "not checked: ") {
		t.Fatalf("condition = %+v", condition)
	}
	got = setState(corev1.PodFailed, corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 137, Reason: "OOMKilled"}})
	if len(got.invalid) != 0 || !strings.Contains(strings.Join(got.undecided, ";"), "exit 137 OOMKilled") {
		t.Fatalf("oom: %+v", got)
	}
	got = setState(corev1.PodSucceeded, corev1.ContainerState{Terminated: &corev1.ContainerStateTerminated{ExitCode: 0}})
	if len(got.invalid) != 0 || len(got.undecided) != 1 { // only the sglang component stays undecided
		t.Fatalf("passed: %+v", got)
	}
}
