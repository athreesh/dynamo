/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
)

// pacingWorkerDCD builds one worker DCD of the "paced" test DGD at a worker hash.
func pacingWorkerDCD(
	t *testing.T,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	workerHash string,
	specReplicas, availableReplicas int32,
) *nvidiacomv1beta1.DynamoComponentDeployment {
	return createTestDCD(t, dgd, &nvidiacomv1alpha1.DynamoComponentDeployment{
		Name:      "paced-worker-" + workerHash[:8],
		Namespace: "default",
		Labels: map[string]string{
			consts.KubeLabelDynamoGraphDeploymentName: "paced",
			consts.KubeLabelDynamoWorkerHash:          workerHash,
		},
		Spec: nvidiacomv1alpha1.DynamoComponentDeploymentSpec{
			DynamoComponentDeploymentSharedSpec: nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				ComponentType: consts.ComponentTypeWorker,
				ServiceName:   "worker",
				Replicas:      new(specReplicas),
			},
		},
		Status: nvidiacomv1alpha1.DynamoComponentDeploymentStatus{
			Service: &nvidiacomv1alpha1.ServiceReplicaStatus{
				Replicas:          specReplicas,
				AvailableReplicas: new(availableReplicas),
			},
		},
	})
}

// pacingAdapter builds the worker's DGDSA, controlled by dgd, carrying a decision.
func pacingAdapter(
	t *testing.T,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	decision rolloutPacingDecision,
) *nvidiacomv1alpha1.DynamoGraphDeploymentScalingAdapter {
	raw, err := json.Marshal(decision)
	require.NoError(t, err)
	return &nvidiacomv1alpha1.DynamoGraphDeploymentScalingAdapter{
		Name:        generateAdapterName(dgd.Name, "worker"),
		Namespace:   dgd.Namespace,
		Annotations: map[string]string{KubeAnnotationRolloutPacingDecision: string(raw)},
		OwnerReferences: []metav1.OwnerReference{{
			APIVersion: nvidiacomv1beta1.GroupVersion.String(),
			Kind:       "DynamoGraphDeployment",
			Name:       dgd.Name,
			UID:        dgd.UID,
			Controller: ptr.To(true),
		}},
	}
}

// TestRolloutPacingFloor covers the §6.2 acceptance cases T1-T4 and T6 against
// the real stepping code: 8 desired replicas, static maxUnavailable 2, so the
// static floor is 6 and maxSurge resolves to 2.
func TestRolloutPacingFloor(t *testing.T) {
	const generation = int64(7)
	now := time.Now()
	valid := rolloutPacingDecision{MinServing: 8, DGDGeneration: generation, ExpiresAt: metav1.NewTime(now.Add(5 * time.Minute)), Writer: "planner-a"}

	tests := []struct {
		name        string
		optIn       bool
		decision    *rolloutPacingDecision
		rolloutAge  time.Duration
		old, oldOK  int32
		new, newOK  int32
		expectOld   int32
		expectNew   int32
		expectedWhy string
		limited     bool
	}{
		{
			name: "T1 the floor removes at most 2 of 10 old replicas", optIn: true, decision: &valid,
			old: 10, oldOK: 10, expectOld: 8, expectNew: 0, expectedWhy: rolloutPacingPlannerFloor, limited: true,
		},
		{
			name: "T4 minServing above desired+maxSurge is capped and the last old replica still goes", optIn: true,
			decision: &rolloutPacingDecision{MinServing: 100, DGDGeneration: generation, ExpiresAt: valid.ExpiresAt},
			old:      1, oldOK: 1, new: 8, newOK: 8, expectOld: 0, expectNew: 8, expectedWhy: rolloutPacingPlannerFloor,
		},
		{
			name: "T4 minServing above desired holds old replicas at desired mid-rollout", optIn: true,
			decision: &rolloutPacingDecision{MinServing: 100, DGDGeneration: generation, ExpiresAt: valid.ExpiresAt},
			old:      8, oldOK: 8, new: 2, newOK: 2, expectOld: 6, expectNew: 2, expectedWhy: rolloutPacingPlannerFloor, limited: true,
		},
		{
			name: "a missing adapter falls back to the static floor", optIn: true,
			old: 10, oldOK: 10, expectOld: 6, expectNew: 0, expectedWhy: rolloutPacingDecisionMissing,
		},
		{
			name: "past the deadline the static floor applies", optIn: true, decision: &valid, rolloutAge: 2 * time.Hour,
			old: 10, oldOK: 10, expectOld: 6, expectNew: 0, expectedWhy: rolloutPacingDeadlinePassed,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a DGD rolling 8 worker replicas with static maxUnavailable 2")
			dgd := createTestDGD("paced", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(int32(8)),
					Annotations:   map[string]string{KubeAnnotationDeploymentRollingUpdateMaxUnavailable: "2"},
				},
			})
			dgd.UID = "paced-uid"
			dgd.Generation = generation
			dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash}
			if tt.optIn {
				dgd.Annotations[KubeAnnotationRolloutPacing] = rolloutPacingPlanner
			}
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
				Phase:     nvidiacomv1beta1.RollingUpdatePhaseInProgress,
				StartTime: ptr.To(metav1.NewTime(now.Add(-tt.rolloutAge - time.Minute))),
			}
			newHash := betaDGDWorkersSpecHash(t, dgd)

			t.Log("Add the old and new generations and the Planner decision")
			objs := []runtime.Object{pacingWorkerDCD(t, dgd, testOldWorkerHash, tt.old, tt.oldOK)}
			if tt.new > 0 {
				objs = append(objs, pacingWorkerDCD(t, dgd, newHash, tt.new, tt.newOK))
			}
			if tt.decision != nil {
				objs = append(objs, pacingAdapter(t, dgd, *tt.decision))
			}
			r := createTestReconcilerWithStatus(dgd, withObjects(objs...))

			t.Log("Step the rollout once")
			result, err := r.buildRollingUpdateContext(context.Background(), dgd)
			require.NoError(t, err)
			assert.Equal(t, tt.expectOld, result.OldWorkerReplicaTargetsByComponent["worker"], "old target")
			assert.Equal(t, tt.expectNew, result.NewWorkerReplicaTargetsByComponent["worker"], "new target")

			t.Log("Check which floor the step used")
			if !tt.optIn {
				assert.Empty(t, result.PacingByComponent)
				return
			}
			pacing := result.PacingByComponent["worker"]
			assert.Equal(t, tt.expectedWhy, pacing.Reason)
			assert.Equal(t, int32(6), pacing.StaticFloor)
			assert.Equal(t, tt.limited, pacing.Limited)
		})
	}
}

func TestResolveRolloutPacingFloor(t *testing.T) {
	now := time.Now()
	future := metav1.NewTime(now.Add(time.Minute))

	tests := []struct {
		name        string
		decision    string
		found       bool
		expectFloor int32
		expectWhy   string
	}{
		{"a floor below the static floor changes nothing", `{"minServing":3,"dgdGeneration":1,"expiresAt":"` + future.UTC().Format(time.RFC3339) + `"}`, true, 6, rolloutPacingPlannerFloor},
		{"a floor between static and desired applies", `{"minServing":7,"dgdGeneration":1,"expiresAt":"` + future.UTC().Format(time.RFC3339) + `"}`, true, 7, rolloutPacingPlannerFloor},
		{"malformed JSON falls back", `{"minServing":`, true, 6, rolloutPacingDecisionMalformed},
		{"a decision without expiry falls back", `{"minServing":8,"dgdGeneration":1}`, true, 6, rolloutPacingDecisionMalformed},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pacing := resolveRolloutPacingFloor(tt.decision, tt.found, 1, time.Time{}, false, now, 8, 2)
			assert.Equal(t, tt.expectFloor, pacing.Floor)
			assert.Equal(t, tt.expectWhy, pacing.Reason)
		})
	}
}
