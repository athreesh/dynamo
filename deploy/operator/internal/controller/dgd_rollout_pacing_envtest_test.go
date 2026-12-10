/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

package controller

import (
	"context"
	"encoding/json"
	"strings"
	"time"

	configv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/config/v1alpha1"
	nvidiacomv1alpha1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1alpha1"
	nvidiacomv1beta1 "github.com/ai-dynamo/dynamo/deploy/operator/api/v1beta1"
	commoncontroller "github.com/ai-dynamo/dynamo/deploy/operator/internal/controller_common"
	. "github.com/onsi/ginkgo/v2"
	. "github.com/onsi/gomega"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/events"
	"sigs.k8s.io/controller-runtime/pkg/client"
)

// Envtest acceptance for §6.2 on the single-node DCD path: 10 ready old
// replicas, an update to 8 desired with static maxUnavailable 2, and a Planner
// decision of minServing 8 on the worker's DGDSA.
var _ = Describe("Planner rollout pacing on the component path", func() {
	DescribeTable("steps the old generation against the Planner floor",
		func(optIn bool, generationOffset int64, expiresIn time.Duration, base, deadline string, expectOld int32, expectReason string) {
			ctx := context.Background()
			name := "pacing-" + strings.ToLower(strings.ReplaceAll(CurrentSpecReport().LeafNodeText, " ", "-"))
			annotations := map[string]string{}
			if optIn {
				annotations[KubeAnnotationRolloutPacing] = rolloutPacingPlanner
			}
			if deadline != "" {
				annotations[KubeAnnotationRolloutPacingDeadline] = deadline
			}
			dgd := &nvidiacomv1beta1.DynamoGraphDeployment{
				Name:        name,
				Namespace:   envtestNamespace,
				Annotations: annotations,
				Spec: nvidiacomv1beta1.DynamoGraphDeploymentSpec{
					BackendFramework: "vllm",
					Annotations:      map[string]string{KubeAnnotationDeploymentRollingUpdateMaxUnavailable: base},
					Components: []nvidiacomv1beta1.DynamoComponentDeploymentSharedSpec{{
						ComponentName: "worker", ComponentType: nvidiacomv1beta1.ComponentTypeWorker,
						Replicas: new(int32(10)), ScalingAdapter: &nvidiacomv1beta1.ScalingAdapter{},
						RuntimeVersionOverride: "1.0.0", PodTemplate: envtestDSTestPodTemplate(),
					}},
				},
			}
			Expect(k8sClient.Create(ctx, dgd)).To(Succeed())
			DeferCleanup(func() { _ = k8sClient.Delete(ctx, dgd) })
			reconciler := &DynamoGraphDeploymentReconciler{
				Client:   k8sClient,
				Recorder: events.NewFakeRecorder(100),
				Config: &configv1alpha1.OperatorConfiguration{
					Discovery: configv1alpha1.DiscoveryConfiguration{Backend: configv1alpha1.DiscoveryBackendKubernetes},
					Namespace: configv1alpha1.NamespaceConfiguration{Restricted: envtestNamespace},
				},
				RuntimeConfig: &commoncontroller.RuntimeConfig{},
			}

			By("deploying 10 ready replicas of the first generation")
			result, current := reconcileCurrentDGDProgram(ctx, reconciler, dgd.Name, dgd.Namespace)
			current = persistWorkloadProgramStatus(ctx, current, result.Status)
			setPacingDCDsAvailable(ctx, current, 10)

			By("updating the image and scaling to 8 in one edit")
			current.Spec.Components[0].PodTemplate.Spec.Containers[0].Image = "busybox:1.37"
			current.Spec.Components[0].Replicas = new(int32(8))
			Expect(admissionBypassClient.Update(ctx, current)).To(Succeed())

			By("publishing Planner's decision on the worker's scaling adapter")
			Expect(k8sClient.Get(ctx, client.ObjectKeyFromObject(current), current)).To(Succeed())
			decision, err := json.Marshal(rolloutPacingDecision{
				MinServing:    8,
				DGDGeneration: current.Generation + generationOffset,
				ExpiresAt:     metav1.NewTime(time.Now().Add(expiresIn)),
				Writer:        "planner-envtest",
			})
			Expect(err).NotTo(HaveOccurred())
			adapter := &nvidiacomv1alpha1.DynamoGraphDeploymentScalingAdapter{}
			Expect(k8sClient.Get(ctx, types.NamespacedName{Name: generateAdapterName(name, "worker"), Namespace: envtestNamespace}, adapter)).To(Succeed())
			if adapter.Annotations == nil {
				adapter.Annotations = map[string]string{}
			}
			adapter.Annotations[KubeAnnotationRolloutPacingDecision] = string(decision)
			Expect(k8sClient.Update(ctx, adapter)).To(Succeed())

			By("reconciling until the rollout steps the old generation")
			for range 3 {
				result, current = reconcileCurrentDGDProgram(ctx, reconciler, dgd.Name, dgd.Namespace)
				current = persistWorkloadProgramStatus(ctx, current, result.Status)
			}
			Expect(current.Status.RollingUpdate).NotTo(BeNil())
			Expect(current.Status.RollingUpdate.Phase).To(Equal(nvidiacomv1beta1.RollingUpdatePhaseInProgress))
			var oldReplicas []int32
			for _, dcd := range ownedEnvtestCutoverDCDs(ctx, current) {
				if dcd.Spec.PodTemplate.Spec.Containers[0].Image == "busybox:1.36" {
					oldReplicas = append(oldReplicas, *dcd.Spec.Replicas)
				}
			}
			Expect(oldReplicas).To(Equal([]int32{expectOld}))

			By("reporting which floor paced the step")
			condition := meta.FindStatusCondition(current.Status.Conditions, conditionTypeRolloutPacing)
			if expectReason == "" {
				Expect(condition).To(BeNil())
				return
			}
			Expect(condition).NotTo(BeNil())
			Expect(condition.Reason).To(Equal(expectReason))
		},
		Entry("T1 a valid floor removes 2", true, int64(0), 5*time.Minute, "2", "", int32(8), rolloutPacingReasonLimiting),
		Entry("T2 an expired floor holds 8", true, int64(0), -time.Minute, "2", "", int32(8), rolloutPacingReasonHolding),
		Entry("T3 a stale generation holds 8", true, int64(-1), 5*time.Minute, "2", "", int32(8), rolloutPacingReasonHolding),
		Entry("T7 a passed deadline uses the safe fallback", true, int64(0), 5*time.Minute, "100%", "1ns", int32(6), rolloutPacingReasonFallback),
		Entry("T6 opted out removes 4", false, int64(0), 5*time.Minute, "2", "", int32(6), ""),
	)
})

// setPacingDCDsAvailable reports every DCD of dgd as fully available at replicas.
func setPacingDCDsAvailable(ctx context.Context, dgd *nvidiacomv1beta1.DynamoGraphDeployment, replicas int32) {
	dcds := ownedEnvtestCutoverDCDs(ctx, dgd)
	Expect(dcds).NotTo(BeEmpty())
	for i := range dcds {
		dcd := &dcds[i]
		dcd.Status.ObservedGeneration = dcd.Generation
		dcd.Status.Component = &nvidiacomv1beta1.ComponentReplicaStatus{
			ComponentKind:     nvidiacomv1beta1.ComponentKindDeployment,
			ComponentNames:    []string{dcd.Name},
			Replicas:          replicas,
			AvailableReplicas: new(replicas),
		}
		dcd.Status.Conditions = []metav1.Condition{{
			Type:               nvidiacomv1beta1.DynamoComponentDeploymentConditionTypeAvailable,
			Status:             metav1.ConditionTrue,
			Reason:             "Ready",
			LastTransitionTime: metav1.Now(),
		}}
		Expect(k8sClient.Status().Update(ctx, dcd)).To(Succeed())
	}
}
