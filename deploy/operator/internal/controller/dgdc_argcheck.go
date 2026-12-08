/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"fmt"
	"regexp"
	"sort"
	"strings"

	nvidiacomv1beta2 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta2"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
)

const dgdcPreflightReasonEngineArgs = "EngineArgsInvalid"

// dgdcArgCheckScript parses argv with the image's own vLLM worker parser on CPU, without
// building the engine or fetching the model. Exit 2 is a parse error, 3 a check failure.
const dgdcArgCheckScript = `import contextlib, io, sys
sys.argv[0] = "python3 -m dynamo.vllm"
err, code, msg = io.StringIO(), 0, "ok"
try:
    from dynamo.vllm.args import _parse_cli_args
    with contextlib.redirect_stderr(err):
        _parse_cli_args(sys.argv[1:])
except SystemExit as e:
    if e.code not in (0, None):
        lines = [l for l in err.getvalue().splitlines() if l.strip()]
        code, msg = 2, lines[-1] if lines else "exit %s" % e.code
except Exception as e:
    code, msg = 3, "%s: %s" % (type(e).__name__, e)
open("/dev/termination-log", "w").write(msg[:1000])
sys.exit(code)
`

// dgdcArgCheck is the argument check's outcome: definite parse errors, and why the rest is
// undecided ("" when every worker parsed).
type dgdcArgCheck struct {
	invalid   []string
	undecided []string
}

var nonDNS = regexp.MustCompile(`[^a-z0-9-]+`)

// argCheckContainers turns every "python3 -m dynamo.vllm" container into a parse-only
// container; other dynamo engine modules have no parser here and are listed.
func argCheckContainers(spec map[string]any) ([]corev1.Container, []string) {
	var containers []corev1.Container
	var unsupported []string
	components, _ := spec["components"].([]any)
	for _, raw := range components {
		component, _ := raw.(map[string]any)
		name, _ := component["name"].(string)
		list, _ := nestedMap(component, "podTemplate", "spec")["containers"].([]any)
		for _, rawContainer := range list {
			container, _ := rawContainer.(map[string]any)
			var argv []string
			for _, key := range []string{"command", "args"} {
				values, _ := container[key].([]any)
				for _, value := range values {
					text, _ := value.(string)
					argv = append(argv, text)
				}
			}
			if len(argv) < 3 || !strings.HasPrefix(argv[0], "python") || argv[1] != "-m" {
				continue
			}
			switch module := argv[2]; module {
			case "dynamo.vllm":
				image, _ := container["image"].(string)
				containers = append(containers, corev1.Container{
					Name:    strings.Trim(nonDNS.ReplaceAllString(strings.ToLower(name), "-"), "-"),
					Image:   image,
					Command: []string{"python3", "-c", dgdcArgCheckScript},
					Args:    argv[3:],
					Env:     []corev1.EnvVar{{Name: "VLLM_TARGET_DEVICE", Value: "cpu"}, {Name: "HF_HUB_OFFLINE", Value: "1"}},
					Resources: corev1.ResourceRequirements{
						Requests: corev1.ResourceList{corev1.ResourceCPU: resource.MustParse("500m"), corev1.ResourceMemory: resource.MustParse("1536Mi")},
						Limits:   corev1.ResourceList{corev1.ResourceCPU: resource.MustParse("2"), corev1.ResourceMemory: resource.MustParse("3Gi")},
					},
				})
			case "dynamo.sglang", "dynamo.trtllm":
				unsupported = append(unsupported, name+" ("+module+")")
			}
		}
	}
	return containers, unsupported
}

// pinnedRuntime returns the approved "repository:tag@sha256:digest" entry for image, matched
// by its repository:tag or exactly, or "" when the image is not approved.
func pinnedRuntime(image string, approved []string) string {
	for _, entry := range approved {
		tagged, _, ok := strings.Cut(entry, "@sha256:")
		if ok && (image == entry || image == tagged) {
			return entry
		}
	}
	return ""
}

// argCheck runs (once per Candidate, whose spec is immutable) a CPU pod owned by the Candidate
// and reads its container results. Only platform-approved, digest-pinned runtimes are run:
// the Candidate chooses which approved runtime, never the executed code.
func (r *DynamoGraphDeploymentCandidatePreflightReconciler) argCheck(ctx context.Context,
	candidate *nvidiacomv1beta2.DynamoGraphDeploymentCandidate, spec map[string]any) (*dgdcArgCheck, error) {
	if len(r.ArgumentCheckImages) == 0 {
		return nil, nil
	}
	containers, unsupported := argCheckContainers(spec)
	result := &dgdcArgCheck{}
	if len(unsupported) > 0 {
		result.undecided = append(result.undecided, "no argument parser for "+strings.Join(unsupported, ", "))
	}
	if len(containers) == 0 {
		return result, nil
	}
	for i := range containers {
		pinned := pinnedRuntime(containers[i].Image, r.ArgumentCheckImages)
		if pinned == "" {
			result.undecided = append(result.undecided, "image "+containers[i].Image+
				" is not in security.preflightArgumentCheckImages; not run")
			return result, nil
		}
		containers[i].Image = pinned
	}
	pod := &corev1.Pod{}
	key := types.NamespacedName{Namespace: candidate.Namespace, Name: "dgdc-args-" + string(candidate.UID)}
	err := r.APIReader.Get(ctx, key, pod)
	if apierrors.IsNotFound(err) {
		pod = &corev1.Pod{
			ObjectMeta: metav1.ObjectMeta{Name: key.Name, Namespace: key.Namespace,
				Labels: map[string]string{"nvidia.com/dgdc-arg-check": "true"}},
			Spec: corev1.PodSpec{
				Containers:                   containers,
				RestartPolicy:                corev1.RestartPolicyNever,
				AutomountServiceAccountToken: ptr.To(false),
				EnableServiceLinks:           ptr.To(false),
				ActiveDeadlineSeconds:        ptr.To(int64(600)),
			},
		}
		secrets := &corev1.SecretList{}
		if err := r.APIReader.List(ctx, secrets, client.InNamespace(candidate.Namespace)); err != nil {
			return nil, err
		}
		for _, secret := range secrets.Items {
			if secret.Type == corev1.SecretTypeDockerConfigJson {
				pod.Spec.ImagePullSecrets = append(pod.Spec.ImagePullSecrets, corev1.LocalObjectReference{Name: secret.Name})
			}
		}
		if err := controllerutil.SetControllerReference(candidate, pod, r.Scheme()); err != nil {
			return nil, err
		}
		if err := r.Create(ctx, pod); err != nil && !apierrors.IsAlreadyExists(err) {
			return nil, err
		}
		result.undecided = append(result.undecided, "check pod started")
		return result, nil
	}
	if err != nil {
		return nil, err
	}
	statuses := map[string]corev1.ContainerStatus{}
	for _, status := range pod.Status.ContainerStatuses {
		statuses[status.Name] = status
	}
	var pending []string
	for _, container := range pod.Spec.Containers {
		status := statuses[container.Name]
		switch terminated := status.State.Terminated; {
		case terminated == nil && status.State.Waiting != nil && status.State.Waiting.Reason != "":
			pending = append(pending, container.Name+": "+status.State.Waiting.Reason)
		case terminated == nil:
			pending = append(pending, container.Name+": "+string(pod.Status.Phase))
		case terminated.ExitCode == 0:
		case terminated.ExitCode == 2:
			result.invalid = append(result.invalid, container.Name+": "+terminated.Message)
		default:
			result.undecided = append(result.undecided, fmt.Sprintf("%s: exit %d %s %s",
				container.Name, terminated.ExitCode, terminated.Reason, strings.TrimSpace(terminated.Message)))
		}
	}
	if pod.Status.Phase == corev1.PodFailed && len(result.invalid) == 0 && len(pending) > 0 {
		pending = []string{"check pod failed: " + pod.Status.Reason}
	}
	if len(pending) > 0 {
		sort.Strings(pending)
		result.undecided = append(result.undecided, "check pod "+pod.Name+" not finished ("+strings.Join(pending, "; ")+")")
	}
	return result, nil
}
