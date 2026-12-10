/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"slices"
	"strings"
	"time"

	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	"github.com/ai-dynamo/dynamo/deploy/operator/internal/dynamo"
	corev1 "k8s.io/api/core/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/apimachinery/pkg/util/intstr"
	"sigs.k8s.io/controller-runtime/pkg/event"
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
	// KubeAnnotationRolloutPacingFallbackMaxUnavailable on a DGD is the
	// maxUnavailable (count or percent) its paced rollouts use once the
	// deadline has passed. Default 25%.
	KubeAnnotationRolloutPacingFallbackMaxUnavailable = "nvidia.com/rollout-pacing-fallback-max-unavailable"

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
// update ends, and false while the update has no recorded start time. A start
// time is only read from a Pending or InProgress status: on the first step of
// a new update the status still holds the previous, completed update's start
// time, which must not count against this one. An unparsable or non-positive
// deadline annotation uses the default.
func rolloutPacingDeadline(dgd *nvidiacomv1beta1.DynamoGraphDeployment) (time.Time, bool) {
	rollingUpdate := dgd.Status.RollingUpdate
	if rollingUpdate == nil || rollingUpdate.StartTime == nil {
		return time.Time{}, false
	}
	if rollingUpdate.Phase != nvidiacomv1beta1.RollingUpdatePhasePending && rollingUpdate.Phase != nvidiacomv1beta1.RollingUpdatePhaseInProgress {
		return time.Time{}, false
	}
	limit := defaultRolloutPacingDeadline
	if d, err := time.ParseDuration(dgd.Annotations[KubeAnnotationRolloutPacingDeadline]); err == nil && d > 0 {
		limit = d
	}
	return rollingUpdate.StartTime.Add(limit), true
}

// rolloutPacingFallbackMaxUnavailable resolves the DGD's post-deadline
// maxUnavailable against desired. The 25% default rounds down but is at least
// 1, so a small fleet with no free capacity can still finish. A valid
// annotation is used as written, so an explicit 0 keeps holding. An invalid
// annotation uses the default.
func rolloutPacingFallbackMaxUnavailable(annotations map[string]string, desired int32) int32 {
	fallback := max(desired/4, 1)
	v := annotations[KubeAnnotationRolloutPacingFallbackMaxUnavailable]
	if v == "" {
		return fallback
	}

	// A set annotation replaces the default only when it parses to a non-negative count.
	value := intstr.Parse(v)
	unavailable, err := intstr.GetScaledValueFromIntOrPercent(&value, int(desired), false)
	if err != nil || unavailable < 0 {
		return fallback
	}
	return int32(unavailable)
}

// resolveRolloutPacingFloor applies §6.2: a valid decision raises the static
// floor desired-maxUnavailable to min(minServing, desired). Without one the
// step holds desired replicas available and says why (R3, R7), so a late or
// silent Planner pauses the rollout instead of dropping capacity. Past the
// deadline the floor is desired-fallbackMaxUnavailable, never below the
// static floor. The ceiling is desired rather than the spec's
// desired+maxSurge: completion requires removing the last old replica while
// new replicas are capped at desired, which a floor above desired forbids
// forever.
func resolveRolloutPacingFloor(
	decisionJSON string,
	found bool,
	generation int64,
	deadline time.Time,
	hasDeadline bool,
	now time.Time,
	desired int32,
	maxUnavailable int32,
	fallbackMaxUnavailable int32,
) dynamo.RolloutPacing {
	staticFloor := desired - maxUnavailable
	pacing := dynamo.RolloutPacing{StaticFloor: staticFloor, Floor: desired}

	// Hold at desired unless a decision is present, current and bound to this generation.
	var decision rolloutPacingDecision
	switch {
	case hasDeadline && !now.Before(deadline):
		pacing.Reason = rolloutPacingDeadlinePassed
		pacing.Floor = max(staticFloor, desired-fallbackMaxUnavailable)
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

// Condition and reasons that report Planner pacing on the DGD (R6, R7).
const (
	conditionTypeRolloutPacing     = "RolloutPacing"
	rolloutPacingReasonApplied     = "PlannerFloorApplied"
	rolloutPacingReasonLimiting    = "PlannerFloorLimiting"
	rolloutPacingReasonHolding     = "HoldingForPlannerFloor"
	rolloutPacingReasonFallback    = "DeadlineFallback"
	rolloutPacingEventHolding      = "RolloutPacingHolding"
	rolloutPacingEventFallback     = "RolloutPacingFallback"
	rolloutPacingEventLimiting     = "RolloutPacingLimited"
	rolloutPacingEventPlannerFloor = "RolloutPacingApplied"
)

// applyRolloutPacing sets the RolloutPacing condition from this step's
// per-component floors and queues one event when its reason changes. A step
// without paced components removes the condition.
func (r *workloadProgramResult) applyRolloutPacing(
	generation int64,
	pacing map[string]dynamo.RolloutPacing,
) {
	// Copy the persisted reason: SetStatusCondition updates the condition in place.
	previousReason := ""
	if previous := meta.FindStatusCondition(r.Status.Conditions, conditionTypeRolloutPacing); previous != nil {
		previousReason = previous.Reason
	}
	if len(pacing) == 0 {
		meta.RemoveStatusCondition(&r.Status.Conditions, conditionTypeRolloutPacing)
		return
	}

	// The deadline fallback outranks a hold, then a limiting floor, then a floor that changed nothing.
	var fallbacks, holding, limited, applied []string
	for _, name := range slices.Sorted(maps.Keys(pacing)) {
		p := pacing[name]
		switch {
		case p.Reason == rolloutPacingDeadlinePassed:
			fallbacks = append(fallbacks, fmt.Sprintf("%s: %s, fallback floor %d", name, p.Reason, p.Floor))
		case p.Reason != rolloutPacingPlannerFloor:
			holding = append(holding, fmt.Sprintf("%s: %s, holding %d until a Planner floor or the deadline", name, p.Reason, p.Floor))
		case p.Limited:
			limited = append(limited, fmt.Sprintf("%s: floor %d above static %d", name, p.Floor, p.StaticFloor))
		default:
			applied = append(applied, fmt.Sprintf("%s: floor %d", name, p.Floor))
		}
	}
	condition := metav1.Condition{Type: conditionTypeRolloutPacing, ObservedGeneration: generation}
	eventType, eventReason := corev1.EventTypeNormal, rolloutPacingEventPlannerFloor
	switch {
	case len(fallbacks) > 0:
		condition.Status, condition.Reason = metav1.ConditionFalse, rolloutPacingReasonFallback
		condition.Message = strings.Join(fallbacks, "; ")
		eventType, eventReason = corev1.EventTypeWarning, rolloutPacingEventFallback
	case len(holding) > 0:
		condition.Status, condition.Reason = metav1.ConditionFalse, rolloutPacingReasonHolding
		condition.Message = strings.Join(holding, "; ")
		eventType, eventReason = corev1.EventTypeWarning, rolloutPacingEventHolding
	case len(limited) > 0:
		condition.Status, condition.Reason = metav1.ConditionTrue, rolloutPacingReasonLimiting
		condition.Message = strings.Join(limited, "; ")
		eventReason = rolloutPacingEventLimiting
	default:
		condition.Status, condition.Reason = metav1.ConditionTrue, rolloutPacingReasonApplied
		condition.Message = strings.Join(applied, "; ")
	}
	meta.SetStatusCondition(&r.Status.Conditions, condition)

	// Events follow the persisted condition's reason, so an unchanged state emits nothing.
	if previousReason != condition.Reason {
		r.Eventf(eventType, eventReason, "Rollout pacing: %s", condition.Message)
	}
}

// rolloutPacingWakeup returns how long until this step's pacing can next
// change without any watched write (R4): the earliest expiry of a decision the
// step applied, or the rollout deadline while it still mattered to the step.
// A time already crossed since the step was computed requeues immediately, so
// a lapse between stepping and scheduling is never dropped. It returns false
// when nothing the step used can still lapse.
func rolloutPacingWakeup(
	dgd *nvidiacomv1beta1.DynamoGraphDeployment,
	pacing map[string]dynamo.RolloutPacing,
	now time.Time,
) (time.Duration, bool) {
	deadline, hasDeadline := rolloutPacingDeadline(dgd)
	var next time.Time
	consider := func(t time.Time) {
		if next.IsZero() || t.Before(next) {
			next = t
		}
	}
	for _, p := range pacing {
		if p.Reason == rolloutPacingPlannerFloor {
			consider(p.ExpiresAt)
		}
		if hasDeadline && p.Reason != rolloutPacingDeadlinePassed {
			consider(deadline)
		}
	}
	if next.IsZero() && len(pacing) > 0 && !hasDeadline {
		// A hold before the rollout's start time is persisted has no deadline yet; look again once it is.
		return time.Second, true
	}
	if next.IsZero() {
		return 0, false
	}
	return max(next.Sub(now), time.Nanosecond), true
}

// rolloutPacingDecisionChanged reports whether a DGDSA update changed
// Planner's decision, which can unblock or slow the owner's rollout (R4).
func rolloutPacingDecisionChanged(e event.UpdateEvent) bool {
	if e.ObjectOld == nil || e.ObjectNew == nil {
		return false
	}
	return e.ObjectOld.GetAnnotations()[KubeAnnotationRolloutPacingDecision] !=
		e.ObjectNew.GetAnnotations()[KubeAnnotationRolloutPacingDecision]
}
