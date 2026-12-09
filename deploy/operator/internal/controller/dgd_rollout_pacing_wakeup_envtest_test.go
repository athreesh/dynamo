//go:build !clustertest

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"encoding/json"
	"testing"
	"time"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	"github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/testing/operatorenv"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/client-go/util/retry"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// TestRolloutPacingWakeups is acceptance test T5: with the DGD controller
// running and nothing else writing, a decision-only DGDSA change reconciles
// the owner DGD, and the DGD requeues itself when the decision expires.
func TestRolloutPacingWakeups(t *testing.T) {
	t.Log("Start production admission and the DGD controller, without a DCD controller")
	env := operatorenv.New(operatorenv.Options{
		Admission:     operatorenv.AdmissionWebhooks{Mutating: true, Validating: true},
		SetupWebhooks: setupProductionWebhooks,
	}).RunT(t)
	config := env.OperatorConfig().DeepCopy()
	config.Namespace.Restricted = env.Namespace()
	env.StartManager(func(mgr ctrl.Manager) error {
		return SetupDynamoGraphDeployment(mgr, DynamoGraphDeploymentSetupOptions{Config: config, RuntimeConfig: env.RuntimeConfig()})
	})
	c := env.Client()

	t.Log("Deploy 10 worker replicas with Planner pacing and static maxUnavailable 2")
	dgd := &v1beta1.DynamoGraphDeployment{
		Name:        "paced-wakeups",
		Namespace:   env.Namespace(),
		Annotations: map[string]string{KubeAnnotationRolloutPacing: rolloutPacingPlanner},
		Spec: v1beta1.DynamoGraphDeploymentSpec{
			BackendFramework: "vllm",
			Annotations:      map[string]string{KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "2"},
			Components: []v1beta1.DynamoComponentDeploymentSharedSpec{{
				ComponentName: "worker", ComponentType: v1beta1.ComponentTypeWorker,
				Replicas: new(int32(10)), ScalingAdapter: &v1beta1.ScalingAdapter{},
				RuntimeVersionOverride: "1.0.0", PodTemplate: envtestDSTestPodTemplate(),
			}},
		},
	}
	require.NoError(t, c.Create(t.Context(), dgd))
	key := client.ObjectKeyFromObject(dgd)

	t.Log("Report the first generation's DCD as 10 available replicas")
	var first v1beta1.DynamoComponentDeployment
	require.EventuallyWithT(t, func(ct *assert.CollectT) {
		list := &v1beta1.DynamoComponentDeploymentList{}
		require.NoError(ct, c.List(t.Context(), list, client.InNamespace(env.Namespace())))
		require.Len(ct, list.Items, 1)
		first = list.Items[0]
	}, 20*time.Second, 50*time.Millisecond)
	first.Status.ObservedGeneration = first.Generation
	first.Status.Component = &v1beta1.ComponentReplicaStatus{
		ComponentKind: v1beta1.ComponentKindDeployment, ComponentNames: []string{first.Name},
		Replicas: 10, AvailableReplicas: new(int32(10)),
	}
	require.NoError(t, c.Status().Update(t.Context(), &first))

	t.Log("Roll the image with no decision published: the static floor applies")
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		if err := c.Get(t.Context(), key, dgd); err != nil {
			return err
		}
		dgd.Spec.Components[0].PodTemplate.Spec.Containers[0].Image = "busybox:1.37"
		return c.Update(t.Context(), dgd)
	}))
	requirePacingReason(t, c, key, rolloutPacingReasonFallback, rolloutPacingDecisionMissing)

	t.Log("Publish a decision: only the DGDSA annotation changes, and the DGD reconciles")
	require.NoError(t, c.Get(t.Context(), key, dgd))
	publishPacingDecision(t, c, dgd, time.Hour)
	requirePacingReason(t, c, key, rolloutPacingReasonApplied, "floor 10")

	t.Log("Shorten the decision's life: the DGD requeues itself at expiresAt and falls back")
	publishPacingDecision(t, c, dgd, 3*time.Second)
	requirePacingReason(t, c, key, rolloutPacingReasonApplied, "floor 10")
	requirePacingReason(t, c, key, rolloutPacingReasonFallback, rolloutPacingDecisionExpired)
}

// publishPacingDecision writes a minServing 10 decision for dgd's generation
// to the worker's DGDSA, as Planner does.
func publishPacingDecision(t *testing.T, c client.Client, dgd *v1beta1.DynamoGraphDeployment, life time.Duration) {
	decision, err := json.Marshal(rolloutPacingDecision{
		MinServing: 10, DGDGeneration: dgd.Generation,
		ExpiresAt: metav1.NewTime(time.Now().Add(life)), Writer: "planner-envtest",
	})
	require.NoError(t, err)
	require.NoError(t, retry.RetryOnConflict(retry.DefaultRetry, func() error {
		adapter := &nvidiacomv1alpha1.DynamoGraphDeploymentScalingAdapter{}
		if err := c.Get(t.Context(), client.ObjectKey{Name: generateAdapterName(dgd.Name, "worker"), Namespace: dgd.Namespace}, adapter); err != nil {
			return err
		}
		if adapter.Annotations == nil {
			adapter.Annotations = map[string]string{}
		}
		adapter.Annotations[KubeAnnotationRolloutPacingDecision] = string(decision)
		return c.Update(t.Context(), adapter)
	}))
}

// requirePacingReason waits for the DGD's RolloutPacing condition.
func requirePacingReason(t *testing.T, c client.Client, key client.ObjectKey, reason, messagePart string) {
	require.EventuallyWithT(t, func(ct *assert.CollectT) {
		dgd := &v1beta1.DynamoGraphDeployment{}
		require.NoError(ct, c.Get(t.Context(), key, dgd))
		condition := meta.FindStatusCondition(dgd.Status.Conditions, conditionTypeRolloutPacing)
		require.NotNil(ct, condition)
		assert.Equal(ct, reason, condition.Reason)
		assert.Contains(ct, condition.Message, messagePart)
	}, 15*time.Second, 50*time.Millisecond)
}
