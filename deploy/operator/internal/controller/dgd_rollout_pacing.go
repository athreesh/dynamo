/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
)

const (
	// KubeAnnotationRolloutPacing set to "planner" on a DGD lets Planner raise
	// the availability floor of its rolling updates.
	KubeAnnotationRolloutPacing = "nvidia.com/rollout-pacing"
	// KubeAnnotationRolloutPacingDeadline bounds how long Planner may pace one
	// rolling update, as a Go duration measured from its start time.
	KubeAnnotationRolloutPacingDeadline = "nvidia.com/rollout-pacing-deadline"
	// KubeAnnotationRolloutPacingDecision on a component's DGDSA carries
	// Planner's floor for that component as JSON (rolloutPacingDecision).
	KubeAnnotationRolloutPacingDecision = "nvidia.com/rollout-pacing-decision"

	rolloutPacingPlanner         = "planner"
	defaultRolloutPacingDeadline = time.Hour
)

// Reasons for the floor one component's step used.
const (
	rolloutPacingPlannerFloor       = "PlannerFloor"
	rolloutPacingDecisionMissing    = "DecisionMissing"
	rolloutPacingDecisionMalformed  = "DecisionMalformed"
	rolloutPacingGenerationMismatch = "GenerationMismatch"
	rolloutPacingDecisionExpired    = "DecisionExpired"
	rolloutPacingDeadlinePassed     = "DeadlinePassed"
)

// rolloutPacingDecision is Planner's published floor for one component.
type rolloutPacingDecision struct {
	MinServing    int32       `json:"minServing"`
	DGDGeneration int64       `json:"dgdGeneration"`
	ExpiresAt     metav1.Time `json:"expiresAt"`
	Writer        string      `json:"writer"`
}

// rolloutPacingEnabled reports whether the DGD opted into Planner pacing.
func rolloutPacingEnabled(dgd *nvidiacomv1beta1.DynamoGraphDeployment) bool {
	return dgd.Annotations[KubeAnnotationRolloutPacing] == rolloutPacingPlanner
}

// rolloutPacingDeadline returns when Planner pacing of the current rolling
// update ends, and false while the update has no recorded start time. An
// unparsable or non-positive deadline annotation uses the default.
func rolloutPacingDeadline(dgd *nvidiacomv1beta1.DynamoGraphDeployment) (time.Time, bool) {
	rollingUpdate := dgd.Status.RollingUpdate
	if rollingUpdate == nil || rollingUpdate.StartTime == nil {
		return time.Time{}, false
	}
	limit := defaultRolloutPacingDeadline
	if d, err := time.ParseDuration(dgd.Annotations[KubeAnnotationRolloutPacingDeadline]); err == nil && d > 0 {
		limit = d
	}
	return rollingUpdate.StartTime.Add(limit), true
}

// resolveRolloutPacingFloor applies §6.2: a valid decision raises the static
// floor desired-maxUnavailable to min(minServing, desired); anything else
// keeps the static floor and says why (R3, R7). The ceiling is desired rather
// than the spec's desired+maxSurge: completion requires removing the last old
// replica while new replicas are capped at desired, which a floor above desired
// forbids forever.
func resolveRolloutPacingFloor(
	decisionJSON string,
	found bool,
	generation int64,
	deadline time.Time,
	hasDeadline bool,
	now time.Time,
	desired int32,
	maxUnavailable int32,
) dynamo.RolloutPacing {
	staticFloor := desired - maxUnavailable
	pacing := dynamo.RolloutPacing{StaticFloor: staticFloor, Floor: staticFloor}

	// Fall back to the static floor unless a decision is present, current and bound to this generation.
	var decision rolloutPacingDecision
	switch {
	case hasDeadline && !now.Before(deadline):
		pacing.Reason = rolloutPacingDeadlinePassed
		return pacing
	case !found:
		pacing.Reason = rolloutPacingDecisionMissing
		return pacing
	case json.Unmarshal([]byte(decisionJSON), &decision) != nil || decision.ExpiresAt.IsZero():
		pacing.Reason = rolloutPacingDecisionMalformed
		return pacing
	case decision.DGDGeneration != generation:
		pacing.Reason = rolloutPacingGenerationMismatch
		return pacing
	case !now.Before(decision.ExpiresAt.Time):
		pacing.Reason = rolloutPacingDecisionExpired
		return pacing
	}

	pacing.Reason = rolloutPacingPlannerFloor
	pacing.Floor = max(staticFloor, min(decision.MinServing, desired))
	pacing.ExpiresAt = decision.ExpiresAt.Time
	return pacing
}

// readRolloutPacingDecision returns the decision annotation on the component's
// DGDSA. A missing adapter, or one the DGD does not control, has no decision.
func (r *dgdWorkerRolloutReconciler) readRolloutPacingDecision(
	ctx context.Context,
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	componentName string,
) (string, bool, error) {
	adapter := &nvidiacomv1alpha1.DynamoGraphDeploymentScalingAdapter{}
	key := types.NamespacedName{Name: generateAdapterName(dgd.Name, componentName), Namespace: dgd.Namespace}
	if err := r.Get(ctx, key, adapter); err != nil {
		if apierrors.IsNotFound(err) {
			return "", false, nil
		}
		return "", false, fmt.Errorf("failed to get scaling adapter %s: %w", key.Name, err)
	}
	if !metav1.IsControlledBy(adapter, dgd) {
		return "", false, nil
	}
	decision, found := adapter.Annotations[KubeAnnotationRolloutPacingDecision]
	return decision, found, nil
}

// rollingStepTargets is the DCD stepping rule: remove old replicas only down to
// minAvailable counting unready ones first, and add new replicas within the
// surge budget. While the new generation cannot serve, the old one stays at
// minAvailable.
func rollingStepTargets(
	desired, maxSurge, minAvailable int32,
	oldState, newState dcdComponentState,
	holdOldGeneration bool,
) (oldTarget, newTarget int32) {
	newUnavailable := max(int32(0), newState.Spec-newState.Available)
	// maxScaledDown is the maximum number of old replicas that can be scaled down
	maxScaledDown := max(int32(0), (oldState.Spec+newState.Spec)-minAvailable-newUnavailable)
	oldUnhealthy := max(int32(0), oldState.Spec-oldState.Available)
	// availableSurplus is how many extra available replicas we have above minAvailable (min 0)
	availableSurplus := max(int32(0), (oldState.Available+newState.Available)-minAvailable)
	oldTarget = max(int32(0), oldState.Spec-min(maxScaledDown, oldUnhealthy+availableSurplus))
	if holdOldGeneration {
		// Keep the old generation at the user's floor while the new one cannot serve.
		oldTarget = max(int32(0), min(oldState.Spec, minAvailable))
	}

	// Surge budget uses Spec (declared intent) like K8s Deployment controller; scheduler enforces actual resource constraints.
	scaleUpBudget := max(int32(0), desired+maxSurge-oldState.Spec-newState.Spec)
	newTarget = min(desired, newState.Spec+scaleUpBudget)
	return oldTarget, newTarget
}
