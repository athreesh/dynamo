/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"cmp"
	"context"
	"encoding/json"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/runtime"
	"k8s.io/utils/ptr"
	"sigs.k8s.io/controller-runtime/pkg/event"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/consts"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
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
		base        string // static maxUnavailable; "2" when empty
		fallback    string // post-deadline maxUnavailable annotation
		replicas    int32  // desired replicas; 8 when zero
		old, oldOK  int32
		new, newOK  int32
		expectOld   int32
		expectNew   int32
		expectedWhy string
		limited     bool
		phase       nvidiacomv1beta1.RollingUpdatePhase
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
			name: "no floor yet holds every desired replica, even on a 100% base", optIn: true, base: "100%",
			old: 10, oldOK: 10, expectOld: 8, expectNew: 0, expectedWhy: rolloutPacingDecisionMissing, limited: true,
		},
		{
			name: "T2 an expired floor holds every desired replica", optIn: true,
			decision: &rolloutPacingDecision{MinServing: 6, DGDGeneration: generation, ExpiresAt: metav1.NewTime(now.Add(-time.Minute))},
			old:      10, oldOK: 10, expectOld: 8, expectNew: 0, expectedWhy: rolloutPacingDecisionExpired, limited: true,
		},
		{
			name: "T3 a floor for another generation holds every desired replica", optIn: true,
			decision: &rolloutPacingDecision{MinServing: 6, DGDGeneration: generation - 1, ExpiresAt: valid.ExpiresAt},
			old:      10, oldOK: 10, expectOld: 8, expectNew: 0, expectedWhy: rolloutPacingGenerationMismatch, limited: true,
		},
		{
			name: "past the deadline a 100% base falls back to 25%, not to the base", optIn: true, decision: &valid,
			rolloutAge: 2 * time.Hour, base: "100%",
			old: 10, oldOK: 10, expectOld: 6, expectNew: 0, expectedWhy: rolloutPacingDeadlinePassed, limited: true,
		},
		{
			name: "past the deadline the fallback annotation sets maxUnavailable", optIn: true, decision: &valid,
			rolloutAge: 2 * time.Hour, base: "100%", fallback: "1",
			old: 10, oldOK: 10, expectOld: 7, expectNew: 0, expectedWhy: rolloutPacingDeadlinePassed, limited: true,
		},
		{
			name: "past the deadline an explicit fallback of 0 keeps holding", optIn: true, decision: &valid,
			rolloutAge: 2 * time.Hour, base: "100%", fallback: "0",
			old: 10, oldOK: 10, expectOld: 8, expectNew: 0, expectedWhy: rolloutPacingDeadlinePassed, limited: true,
		},
		{
			name: "past the deadline 3 replicas with a pending surge pod still free one slot", optIn: true, decision: &valid,
			rolloutAge: 2 * time.Hour, base: "100%", replicas: 3,
			old: 3, oldOK: 3, new: 1, expectOld: 2, expectNew: 1, expectedWhy: rolloutPacingDeadlinePassed, limited: true,
		},
		{
			name: "past the deadline a single replica is replaced", optIn: true, decision: &valid,
			rolloutAge: 2 * time.Hour, base: "100%", replicas: 1,
			old: 1, oldOK: 1, new: 1, expectOld: 0, expectNew: 1, expectedWhy: rolloutPacingDeadlinePassed,
		},
		{
			name: "past the deadline a base stricter than the fallback keeps its own floor", optIn: true, decision: &valid,
			rolloutAge: 2 * time.Hour, base: "1",
			old: 10, oldOK: 10, expectOld: 7, expectNew: 0, expectedWhy: rolloutPacingDeadlinePassed,
		},
		{
			name: "the previous completed rollout's start time sets no deadline on the first step", optIn: true,
			rolloutAge: 2 * time.Hour, phase: nvidiacomv1beta1.RollingUpdatePhaseCompleted,
			old: 10, oldOK: 10, expectOld: 8, expectNew: 0, expectedWhy: rolloutPacingDecisionMissing, limited: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Build a DGD rolling the worker replicas with the static maxUnavailable")
			base := cmp.Or(tt.base, "2")
			dgd := createTestDGD("paced", map[string]*nvidiacomv1alpha1.DynamoComponentDeploymentSharedSpec{
				"worker": {
					ComponentType: consts.ComponentTypeWorker,
					Replicas:      new(cmp.Or(tt.replicas, 8)),
					Annotations:   map[string]string{KubeAnnotationDeploymentRollingUpdateMaxUnavailable: base},
				},
			})
			dgd.UID = "paced-uid"
			dgd.Generation = generation
			dgd.Annotations = map[string]string{consts.AnnotationCurrentWorkerHashV2: testOldWorkerHash}
			if tt.optIn {
				dgd.Annotations[KubeAnnotationRolloutPacing] = rolloutPacingPlanner
			}
			if tt.fallback != "" {
				dgd.Annotations[KubeAnnotationRolloutPacingFallbackMaxUnavailable] = tt.fallback
			}
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{
				Phase:     cmp.Or(tt.phase, nvidiacomv1beta1.RollingUpdatePhaseInProgress),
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
			_, staticMaxUnavailable := resolveRollingUpdateParams(map[string]string{KubeAnnotationDeploymentRollingUpdateMaxUnavailable: base}, 8)
			assert.Equal(t, 8-staticMaxUnavailable, pacing.StaticFloor)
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
		{"malformed JSON holds at desired", `{"minServing":`, true, 8, rolloutPacingDecisionMalformed},
		{"a decision without expiry holds at desired", `{"minServing":6,"dgdGeneration":1}`, true, 8, rolloutPacingDecisionMalformed},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			pacing := resolveRolloutPacingFloor(tt.decision, tt.found, 1, time.Time{}, false, now, 8, 2, 2)
			assert.Equal(t, tt.expectFloor, pacing.Floor)
			assert.Equal(t, tt.expectWhy, pacing.Reason)
		})
	}
}

func TestApplyRolloutPacing(t *testing.T) {
	applied := dynamo.RolloutPacing{Reason: rolloutPacingPlannerFloor, StaticFloor: 6, Floor: 8}
	limited := dynamo.RolloutPacing{Reason: rolloutPacingPlannerFloor, StaticFloor: 6, Floor: 8, Limited: true}
	expired := dynamo.RolloutPacing{Reason: rolloutPacingDecisionExpired, StaticFloor: 6, Floor: 8}
	pastDeadline := dynamo.RolloutPacing{Reason: rolloutPacingDeadlinePassed, StaticFloor: 0, Floor: 6}

	tests := []struct {
		name           string
		previousReason string
		pacing         map[string]dynamo.RolloutPacing
		expectReason   string
		expectEvent    string
	}{
		{"no paced components removes the condition", rolloutPacingReasonLimiting, nil, "", ""},
		{"a hold outranks a limiting floor and warns", rolloutPacingReasonLimiting, map[string]dynamo.RolloutPacing{"a": limited, "b": expired}, rolloutPacingReasonHolding, rolloutPacingEventHolding},
		{"the deadline fallback outranks a hold and warns", rolloutPacingReasonHolding, map[string]dynamo.RolloutPacing{"a": expired, "b": pastDeadline}, rolloutPacingReasonFallback, rolloutPacingEventFallback},
		{"a newly limiting floor emits an event", rolloutPacingReasonApplied, map[string]dynamo.RolloutPacing{"a": limited}, rolloutPacingReasonLimiting, rolloutPacingEventLimiting},
		{"an unchanged reason emits nothing", rolloutPacingReasonLimiting, map[string]dynamo.RolloutPacing{"a": limited}, rolloutPacingReasonLimiting, ""},
		{"a floor that changed nothing is reported as applied", "", map[string]dynamo.RolloutPacing{"a": applied}, rolloutPacingReasonApplied, rolloutPacingEventPlannerFloor},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Log("Start from the previously persisted condition")
			result := workloadProgramResult{}
			if tt.previousReason != "" {
				meta.SetStatusCondition(&result.Status.Conditions, metav1.Condition{
					Type: conditionTypeRolloutPacing, Status: metav1.ConditionTrue, Reason: tt.previousReason,
				})
			}

			t.Log("Apply this step's pacing")
			result.applyRolloutPacing(3, tt.pacing)
			condition := meta.FindStatusCondition(result.Status.Conditions, conditionTypeRolloutPacing)
			if tt.expectReason == "" {
				assert.Nil(t, condition)
			} else {
				require.NotNil(t, condition)
				assert.Equal(t, tt.expectReason, condition.Reason)
				assert.Equal(t, int64(3), condition.ObservedGeneration)
			}
			if tt.expectEvent == "" {
				assert.Empty(t, result.Events)
				return
			}
			require.Len(t, result.Events, 1)
			assert.Equal(t, tt.expectEvent, result.Events[0].Reason)
			wantType := corev1.EventTypeNormal
			if tt.expectEvent == rolloutPacingEventFallback || tt.expectEvent == rolloutPacingEventHolding {
				wantType = corev1.EventTypeWarning
			}
			assert.Equal(t, wantType, result.Events[0].Type)
		})
	}
}

func TestRolloutPacingWakeup(t *testing.T) {
	now := time.Now()
	started := metav1.NewTime(now.Add(-50 * time.Minute))
	expiresSoon := dynamo.RolloutPacing{Reason: rolloutPacingPlannerFloor, ExpiresAt: now.Add(2 * time.Minute)}
	expiresLater := dynamo.RolloutPacing{Reason: rolloutPacingPlannerFloor, ExpiresAt: now.Add(20 * time.Minute)}
	holding := dynamo.RolloutPacing{Reason: rolloutPacingDecisionExpired}
	lapsed := dynamo.RolloutPacing{Reason: rolloutPacingPlannerFloor, ExpiresAt: now.Add(-time.Millisecond)}
	pastDeadline := dynamo.RolloutPacing{Reason: rolloutPacingDeadlinePassed}
	overdue := metav1.NewTime(now.Add(-61 * time.Minute))

	tests := []struct {
		name      string
		pacing    map[string]dynamo.RolloutPacing
		startTime *metav1.Time
		expectOK  bool
		expect    time.Duration
	}{
		{"no paced component never wakes", nil, &started, false, 0},
		{"the earliest decision expiry wins", map[string]dynamo.RolloutPacing{"a": expiresLater, "b": expiresSoon}, &started, true, 2 * time.Minute},
		{"the deadline wins when it comes first", map[string]dynamo.RolloutPacing{"a": expiresLater}, &started, true, 10 * time.Minute},
		{"a hold wakes at the deadline", map[string]dynamo.RolloutPacing{"a": holding}, &started, true, 10 * time.Minute},
		{"a hold without a start time looks again once it is persisted", map[string]dynamo.RolloutPacing{"a": holding}, nil, true, time.Second},
		{"S009 an expiry crossed after the step requeues at once", map[string]dynamo.RolloutPacing{"a": lapsed}, &started, true, time.Nanosecond},
		{"S009 a deadline crossed after the step requeues at once", map[string]dynamo.RolloutPacing{"a": expiresLater}, &overdue, true, time.Nanosecond},
		{"a step that already saw the deadline does not spin", map[string]dynamo.RolloutPacing{"a": pastDeadline}, &overdue, false, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{}
			dgd.Status.RollingUpdate = &nvidiacomv1beta1.RollingUpdateStatus{Phase: nvidiacomv1beta1.RollingUpdatePhaseInProgress, StartTime: tt.startTime}
			wakeup, ok := rolloutPacingWakeup(dgd, tt.pacing, now)
			assert.Equal(t, tt.expectOK, ok)
			assert.Equal(t, tt.expect, wakeup)
		})
	}
}

func TestRolloutPacingDecisionChanged(t *testing.T) {
	adapter := func(annotations map[string]string) *nvidiacomv1alpha1.DynamoGraphDeploymentScalingAdapter {
		return &nvidiacomv1alpha1.DynamoGraphDeploymentScalingAdapter{Annotations: annotations}
	}
	decision := map[string]string{KubeAnnotationRolloutPacingDecision: `{"minServing":8}`}
	other := map[string]string{KubeAnnotationRolloutPacingDecision: `{"minServing":9}`}
	fence := map[string]string{"dynamo.nvidia.com/planner-writer-fence": "w2"}

	tests := []struct {
		name     string
		old, new map[string]string
		expect   bool
	}{
		{"a new decision wakes the owner", nil, decision, true},
		{"a changed decision wakes the owner", decision, other, true},
		{"a removed decision wakes the owner", decision, nil, true},
		{"an unchanged decision does not", decision, decision, false},
		{"other annotation changes do not", fence, nil, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expect, rolloutPacingDecisionChanged(event.UpdateEvent{ObjectOld: adapter(tt.old), ObjectNew: adapter(tt.new)}))
		})
	}
}
