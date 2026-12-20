"""Offline experiment: compare complete fixed-target Cartesian continuations.

This does not predict moving operator targets or the physical arm. It only
rejects locally attractive proposals whose complete reference continuation has
a larger integrated task error than the valid native trajectory. No runtime
entry point selects this class. All analytic motion constraints remain owned
by TaskSpaceReferenceShaper and SynchronizedReferenceShaper.
"""
from __future__ import annotations

import numpy as np
import pinocchio as pin

from .task_space_reference_shaper import TaskSpaceReferenceShaper


class ContinuationTaskReferenceShaper(TaskSpaceReferenceShaper):
    def __init__(self, *args, **kwargs):
        # Joint endpoint distance and one-sample pose error are deliberately
        # replaced by a full-continuation task objective in this experiment.
        kwargs.update(joint_distance_guard=False)
        kwargs.setdefault('pose_progress_guard', False)
        super().__init__(*args, **kwargs)
        self._quadratures = {n: np.polynomial.legendre.leggauss(n) for n in (16, 32)}
        self.cost_statistics = dict(evaluated=0, accepted=0, rejected=0,
                                    quadrature_inconclusive=0,
                                    objective='integral_translation_m2_plus_rotation_rad2',
                                    future_target=('current_requested_ik_pose_held_fixed' if self.task_endpoint == 'requested'
                                                   else 'current_effective_joint_target_held_fixed'))
        self._cost_context = None
        self._cost_result = None

    def _integrate(self, trajectory, start, duration, desired, nodes):
        if duration <= 0:
            return np.zeros(2)
        x, w = self._quadratures[nodes]
        total = np.zeros(2)
        for time, weight in zip(start + duration*(x+1)/2, w):
            pose = self._pose(trajectory(float(time)))
            position = desired.translation-pose.translation
            rotation = pin.log3(pose.rotation.T@desired.rotation)
            total += weight*np.array([position@position, rotation@rotation])
        return total*duration/2

    def _continuation_costs(self, candidate, nodes):
        p0, v0, a0, dt, previous_cache, previous_elapsed = self._cost_context
        native = self._cache
        # A newly calculated native trajectory begins at the original state;
        # fallback/reuse continues the previous cache from its previous time.
        native_start = previous_elapsed if native is previous_cache else 0.
        native_end = self._elapsed
        endpoint=(self._requested_task_target if self.task_endpoint == 'requested' else self.effective_target)
        desired = self._pose(endpoint)
        a1 = np.asarray(candidate.at_time(0.)[2])
        jerk = (a1-a0)/dt
        prefix = lambda time: p0+v0*time+.5*a0*time*time+jerk*time**3/6
        native_prefix = lambda time: np.asarray(native.at_time(min(native_start+time, native.duration))[0])
        native_tail = lambda time: np.asarray(native.at_time(min(native_end+time, native.duration))[0])
        candidate_tail = lambda time: np.asarray(candidate.at_time(min(time, candidate.duration))[0])
        # Use one common horizon, including endpoint dwell if a fallback cache
        # ends at a previous target. Stopping the integrals at different times
        # would reward short but incorrect fallback endpoints.
        remaining = max(native.duration-native_end, candidate.duration, 0.)
        old = self._integrate(native_prefix, 0., dt, desired, nodes)
        new = self._integrate(prefix, 0., dt, desired, nodes)
        old += self._integrate(native_tail, 0., remaining, desired, nodes)
        new += self._integrate(candidate_tail, 0., remaining, desired, nodes)
        return np.asarray([old, new])

    def _within_position_bounds(self, trajectory):
        if not super()._within_position_bounds(trajectory):
            return False
        # The native Ruckig calculation is checked before its cache swap. The
        # independently constructed candidate tail is the later second call.
        if trajectory is self._work or self._cost_context is None:
            return True
        coarse = self._continuation_costs(trajectory, 16)
        fine = self._continuation_costs(trajectory, 32)
        if not np.isfinite(np.r_[coarse.ravel(), fine.ravel()]).all():
            raise ValueError('Nonfinite continuation task cost')
        delta = float(np.sum(fine[0])-np.sum(fine[1]))
        # This is an explicit quadrature error indicator, not a mathematical
        # error bound. Near ties are rejected rather than reported as wins.
        error = float(4*np.sum(abs(fine-coarse)))
        threshold = max(1e-12, 1e-9*float(np.max(fine)), error)
        accepted = delta > threshold
        self._cost_result = dict(native=fine[0].tolist(), candidate=fine[1].tolist(),
                                 improvement=delta, quadrature_indicator=error,
                                 acceptance_threshold=threshold, accepted=accepted)
        self.cost_statistics['evaluated'] += 1
        self.cost_statistics['accepted' if accepted else 'rejected'] += 1
        self.cost_statistics['quadrature_inconclusive'] += int(abs(delta) <= threshold)
        return accepted

    def step(self, target, dt):
        self._cost_context = (*[x.copy() for x in self.state], float(dt),
                              self._cache, self._elapsed)
        self._cost_result = None
        try:
            result = super().step(target, dt)
            if self._cost_result is not None:
                self.last_diagnostic['continuation_cost'] = self._cost_result
                if not self._cost_result['accepted']:
                    self.last_diagnostic['task_decision'] = 'continuation_task_cost_not_improved'
            return result
        finally:
            self._cost_context = None
