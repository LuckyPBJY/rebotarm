"""Synchronized trajectory reference for explicitly selected control profiles.

Ruckig state-to-state calculations run locally with zero terminal velocity and
acceleration. Phase synchronization falls back to time synchronization when the
current multi-axis state is not phase compatible. This is joint-space reference
coordination, not Cartesian path or measured-arm tracking control.

An accepted trajectory must satisfy position bounds over its entire duration.
If replanning fails, an existing valid trajectory may continue from its current
time. No extrapolation beyond that trajectory's endpoint is allowed. Stops and
rebases still use the separate controller hold/reset path.
"""
from __future__ import annotations

import importlib
import math
import numpy as np

from .reference_shaper import JointReferenceShaper


class TrajectoryPlanningError(RuntimeError):
    pass


def ruckig_reference_state(p, v, a, vmax, amax, jmax):
    """Remove only machine-roundoff violations before strict Ruckig validation.

    Accepted polynomial samples can be a few ULPs outside a bound although the
    trajectory is valid. Feeding that noise back into Ruckig rejects a new goal
    and unnecessarily continues an old cached trajectory. This is reference
    arithmetic, never measured-feedback correction or relaxed motion limits.
    Material violations are left intact for Ruckig to reject normally.
    """
    p, v, a = (np.asarray(x, float).copy() for x in (p, v, a))
    vmax, amax, jmax = (np.asarray(x, float) for x in (vmax, amax, jmax))
    eps = np.finfo(float).eps
    speed_roundoff = 64*eps*np.maximum(1., vmax)
    accel_roundoff = 64*eps*np.maximum(1., amax)
    interior = np.nextafter(vmax, 0.)
    v = np.where(abs(v) <= vmax+speed_roundoff, np.clip(v, -interior, interior), v)
    a = np.where(abs(a) <= amax+accel_roundoff, np.clip(a, -amax, amax), a)
    # Ruckig additionally validates the speed reached while bringing current
    # acceleration to zero at maximum jerk. Rounding can violate this curved
    # viability boundary too; move velocity inward by only roundoff magnitude.
    sign = np.sign(a)
    excess = sign*v+a*a/(2*jmax)-vmax
    tiny = (excess > 0.) & (excess <= speed_roundoff)
    v = np.where(tiny, v-sign*(excess+4*eps*np.maximum(1., vmax)), v)
    return p, v, a


def trajectory_position_bounds(trajectory):
    """Check endpoints and every velocity root in each cubic position segment.

This independently checks the complete generated trajectory, including braking
and terminal segments. A sampled-grid check or segment-endpoint extrema alone
can miss overshoot inside a constant-acceleration segment.
    """
    if len(trajectory.profiles) != 1:
        raise ValueError('Only local state-to-state trajectories are supported')
    lower, upper = [], []
    for profile in trajectory.profiles[0]:
        values = [float(profile.p[0]), float(profile.pf)]
        for group in (profile.brake, profile, profile.accel):
            for i, duration in enumerate(group.t):
                if duration <= 0:
                    continue
                p, v, a, j = (float(getattr(group, key)[i]) for key in ('p', 'v', 'a', 'j'))
                roots = [0., float(duration)]
                if abs(j) < 1e-14:
                    if abs(a) > 1e-14:
                        roots.append(-v/a)
                else:
                    discriminant = a*a-2*j*v
                    if discriminant >= 0:
                        root = math.sqrt(discriminant)
                        roots += [(-a+root)/j, (-a-root)/j]
                values.extend(p+v*t+.5*a*t*t+j*t*t*t/6
                              for t in roots if 0 <= t <= duration)
        if not np.isfinite(values).all():
            raise TrajectoryPlanningError('Nonfinite trajectory polynomial')
        lower.append(min(values));upper.append(max(values))
    return np.asarray(lower), np.asarray(upper)


class SynchronizedReferenceShaper(JointReferenceShaper):
    def __init__(self, vmax, amax, jmax, omega=7.5, *, lower=None, upper=None,
                 synchronization='phase', target_filter_tau=0., target_filter_tau_max=None,
                 filter_speed_scale=.05, filter_velocity_tau=.1):
        super().__init__(vmax, amax, jmax, omega=omega)
        for name in ('vmax', 'amax', 'jmax'):
            if not np.all(np.isfinite(getattr(self, name)) & (getattr(self, name) > 0)):
                raise ValueError(f'{name} must contain finite positive limits')
        self.lower = np.full(self.n, -np.inf) if lower is None else np.asarray(lower, float).copy()
        self.upper = np.full(self.n, np.inf) if upper is None else np.asarray(upper, float).copy()
        if (self.lower.shape != (self.n,) or self.upper.shape != (self.n,)
                or np.isnan(np.r_[self.lower, self.upper]).any() or np.any(self.lower >= self.upper)):
            raise ValueError('Invalid position bounds')
        if synchronization not in ('phase', 'time', 'independent'):
            raise ValueError('Unknown synchronization strategy')
        self.target_filter_tau = float(target_filter_tau)
        if not np.isfinite(self.target_filter_tau) or self.target_filter_tau < 0:
            raise ValueError('Target filter time constant must be finite and nonnegative')
        self.target_filter_tau_max = target_filter_tau_max
        self.filter_speed_scale = float(filter_speed_scale)
        self.filter_velocity_tau = float(filter_velocity_tau)
        if target_filter_tau_max is not None:
            self.target_filter_tau_max = float(target_filter_tau_max)
            if (not np.isfinite([self.target_filter_tau_max, self.filter_speed_scale,
                                self.filter_velocity_tau]).all()
                    or self.target_filter_tau <= 0 or self.target_filter_tau_max < self.target_filter_tau
                    or self.filter_speed_scale <= 0 or self.filter_velocity_tau <= 0):
                raise ValueError('Invalid adaptive target filter configuration')
        self._r = importlib.import_module('ruckig')
        self._otg = self._r.Ruckig(self.n)
        self._input = self._r.InputParameter(self.n)
        self._input.synchronization = {
            'phase': self._r.Synchronization.Phase,
            'time': self._r.Synchronization.Time,
            'independent': self._r.Synchronization.No,
        }[synchronization]
        self.synchronization = synchronization
        self._work = self._r.Trajectory(self.n)
        self._cache = None
        self._cached_target = None
        self.effective_target = None
        self._filter_previous_target = None
        self._filter_velocity = np.zeros(self.n)
        self._elapsed = 0.
        self.fallback_count = 0
        self.last_diagnostic = {}

    def _vector(self, values, name):
        result = np.asarray(values, dtype=float).reshape(-1)
        if result.shape != (self.n,) or not np.isfinite(result).all():
            raise ValueError(f'{name} must contain n finite values')
        return result.copy()

    def reset(self, p, v=None, a=None):
        p = self._vector(p, 'position')
        v = np.zeros(self.n) if v is None else self._vector(v, 'velocity')
        a = np.zeros(self.n) if a is None else self._vector(a, 'acceleration')
        future_speed = np.where(a >= 0, v + a*a/(2*self.jmax), -v + a*a/(2*self.jmax))
        if (np.any(p < self.lower - 1e-10) or np.any(p > self.upper + 1e-10)
                or np.any(abs(v) > self.vmax + 1e-10) or np.any(abs(a) > self.amax + 1e-10)
                or np.any(future_speed > self.vmax + 1e-10)):
            raise ValueError('Reset state violates position/velocity/acceleration viability')
        super().reset(np.clip(p, self.lower, self.upper), v=v, a=a)
        self._cache = None
        self._cached_target = None
        self.effective_target = self.p.copy()
        self._filter_previous_target = None
        self._filter_velocity = np.zeros(self.n)
        self._elapsed = 0.
        self.last_diagnostic = dict(reset=True)

    def _cache_matches_state(self):
        if self._cache is None:
            return False
        expected = self._cache.at_time(self._elapsed)
        return all(np.allclose(x, y, rtol=0, atol=1e-9)
                   for x, y in zip(expected, (self.p, self.v, self.a)))

    def _within_position_bounds(self, trajectory):
        lower, upper = trajectory_position_bounds(trajectory)
        return bool(np.all(lower >= self.lower-1e-10) and np.all(upper <= self.upper+1e-10))

    def _retry_numerical_terminal(self, inp, dt):
        """Retry a sub-cycle, near-rest terminal solve with simpler sync.

        Ruckig documents absolute terminal position accuracy of1e-8. Time
        synchronization can exceed that tiny remaining displacement near a
        joint bound. Phase or independent retries reach the same endpoint;
        full polynomial bounds and ordinary motion constraints stay enforced.
        """
        if (self.synchronization != 'time' or self._work.duration > dt
                or np.max(abs(np.asarray(inp.target_position)-self.p)) > 1e-6
                or np.max(abs(self.v)) > 1e-5 or np.max(abs(self.a)) > 1e-4):
            return False
        previous=inp.synchronization
        try:
            for mode in (self._r.Synchronization.Phase,self._r.Synchronization.No):
                inp.synchronization=mode
                self._otg.validate_input(inp,True,True)
                result=self._otg.calculate(inp,self._work)
                terminal=np.asarray(self._work.at_time(self._work.duration)[0])
                if (int(result)>=0 and self._within_position_bounds(self._work)
                        and np.max(abs(terminal-np.asarray(inp.target_position)))<=1e-10):
                    return True
            return False
        finally:
            inp.synchronization=previous

    def step(self, target, dt):
        target = self._vector(target, 'target')
        if not np.isfinite(dt) or dt <= 0 or dt > self.max_dt or dt < self.min_dt:
            raise ValueError('dt must be finite and within the supported control-period range')
        target = np.clip(target, self.lower, self.upper)
        if not self._initialized:
            self.reset(target)
            return self.p.copy()
        cached = self._cache_matches_state()
        requested_target = target.copy()
        velocity_estimate = self._filter_velocity.copy()
        filter_tau = self.target_filter_tau
        if self.target_filter_tau_max is not None:
            velocity = (np.zeros(self.n) if self._filter_previous_target is None
                        else (target-self._filter_previous_target)/float(dt))
            velocity_estimate += -np.expm1(-float(dt)/self.filter_velocity_tau)*(velocity-velocity_estimate)
            ratio = min(float(np.max(abs(velocity_estimate)))/self.filter_speed_scale, 1e6)
            blend = ratio*ratio/(1.+ratio*ratio)
            filter_tau = self.target_filter_tau_max+(self.target_filter_tau-self.target_filter_tau_max)*blend
        if self.target_filter_tau:
            alpha = -np.expm1(-float(dt)/filter_tau)
            target = self.effective_target + alpha*(target-self.effective_target)
        # Reuse a trajectory for a stable target. Re-solving identical goals
        # needlessly can lose phase compatibility to numerical roundoff.
        unchanged = cached and np.array_equal(target, self._cached_target)
        inp = self._input
        p_in, v_in, a_in = ruckig_reference_state(
            self.p, self.v, self.a, self.vmax, self.amax, self.jmax)
        inp.current_position = p_in.tolist()
        inp.current_velocity = v_in.tolist()
        inp.current_acceleration = a_in.tolist()
        inp.target_position = target.tolist()
        inp.target_velocity = [0.] * self.n
        inp.target_acceleration = [0.] * self.n
        inp.max_velocity = self.vmax.tolist()
        inp.max_acceleration = self.amax.tolist()
        inp.max_jerk = self.jmax.tolist()
        reason = ''
        numerical_retry = False
        if not unchanged:
            try:
                self._otg.validate_input(inp, True, True)
                result = self._otg.calculate(inp, self._work)
                if int(result) < 0:
                    reason = f'Ruckig calculation returned {result}'
                elif not self._within_position_bounds(self._work):
                    numerical_retry = self._retry_numerical_terminal(inp,float(dt))
                    if not numerical_retry:
                        reason = 'New trajectory crosses a position bound'
            except self._r.RuckigError as error:
                reason = str(error)
        if reason or unchanged:
            if not cached:
                raise TrajectoryPlanningError(reason + '; no valid continuation is available')
            sample_time = min(self._elapsed + float(dt), self._cache.duration)
            trajectory = self._cache
            self.fallback_count += int(bool(reason))
        else:
            sample_time = min(float(dt), self._work.duration)
            trajectory = self._work
        p, v, a = [np.asarray(x, float) for x in trajectory.at_time(sample_time)]
        if (not np.isfinite(np.r_[p, v, a]).all()
                or np.any(p < self.lower - 1e-9) or np.any(p > self.upper + 1e-9)
                or np.any(abs(v) > self.vmax + 1e-8) or np.any(abs(a) > self.amax + 1e-8)
                or np.any(abs(a - self.a) > self.jmax*float(dt) + 1e-7)):
            raise TrajectoryPlanningError('Trajectory sample violated a motion constraint')
        if not reason and not unchanged:
            old_cache = self._cache
            self._cache = self._work
            self._work = old_cache if old_cache is not None else self._r.Trajectory(self.n)
            self._cached_target = target.copy()
        self.p, self.v, self.a = np.clip(p, self.lower, self.upper), v.copy(), a.copy()
        self.effective_target = target.copy()
        self._filter_previous_target = requested_target
        self._filter_velocity = velocity_estimate
        self._elapsed = sample_time
        self.last_diagnostic = dict(fallback=bool(reason), replanned=not (reason or unchanged), reason=reason,
                                    numerical_terminal_retry=numerical_retry,
                                    target_filter_tau_s=filter_tau,
                                    planned_duration_s=float(trajectory.duration))
        return self.p.copy()
