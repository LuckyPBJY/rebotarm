"""Transactional, opt-in guard around an integrating Placo IK solve.

Normal solves are unchanged. A large step is solved again from the same seed
with native QP velocity constraints, rather than clipping individual joints.
This bounds IK targets; it does not model physical tracking or load support.
"""
from __future__ import annotations

import numpy as np


class IKStepGuard:
    def __init__(self, solver, robot, joint_names, lower, upper, max_step):
        self.solver = solver
        self.robot = robot
        self.q_indices = np.array([
            robot.model.joints[robot.model.getJointId(n)].idx_q for n in joint_names
        ])
        self.v_indices = np.array([
            robot.model.joints[robot.model.getJointId(n)].idx_v for n in joint_names
        ])
        self.lower = np.asarray(lower, dtype=float).copy()
        self.upper = np.asarray(upper, dtype=float).copy()
        self.max_step = float(max_step)
        n = len(joint_names)
        if (self.lower.shape != (n,) or self.upper.shape != (n,)
                or not np.isfinite(np.r_[self.lower, self.upper, self.max_step]).all()
                or np.any(self.lower >= self.upper) or self.max_step <= 0):
            raise ValueError('IK guard requires finite bounds and a positive step')
        self.last = {}
        self.counts = dict(normal=0, retried=0, rejected=0)

    def __getattr__(self, name):
        return getattr(self.solver, name)

    @property
    def dt(self):
        return self.solver.dt

    @dt.setter
    def dt(self, value):
        self.solver.dt = value

    def _restore(self, seed, derivatives):
        self.robot.state.q = seed.copy()
        for name, value in derivatives.items():
            setattr(self.robot.state, name, value.copy())
        self.robot.update_kinematics()

    def _valid(self, seed, *, bounded):
        q = np.asarray(self.robot.state.q)
        arm = q[self.q_indices]
        return bool(np.isfinite(q).all()
                    and np.all(arm >= self.lower - 1e-7)
                    and np.all(arm <= self.upper + 1e-7)
                    and (not bounded or np.all(
                        abs(arm - seed[self.q_indices]) <= self.max_step + 1e-7)))

    def solve(self, integrate=True):
        if not integrate:
            raise ValueError('IKStepGuard supports integrating solves only')
        seed = np.asarray(self.robot.state.q).copy()
        derivatives = {name: np.asarray(getattr(self.robot.state, name)).copy()
                       for name in ('qd', 'qdd')}
        if not np.isfinite(seed).all():
            raise ValueError('Cannot recover IK from a nonfinite seed')
        if not np.isfinite(self.solver.dt) or self.solver.dt <= 0:
            raise ValueError('IK solver dt must be finite and positive')
        self.last = dict(retried=False, rejected=False, raw_max_step_rad=0., error='')
        try:
            result = self.solver.solve(True)
            if not self._valid(seed, bounded=False):
                raise RuntimeError('IK produced a nonfinite or out-of-bounds state')
            raw_step = float(np.max(abs(
                self.robot.state.q[self.q_indices] - seed[self.q_indices])))
            self.last['raw_max_step_rad'] = raw_step
            if raw_step <= self.max_step + 1e-7:
                self.counts['normal'] += 1
                return result
            self.last['retried'] = True
            self.counts['retried'] += 1
            velocity_limits = self.robot.model.velocityLimit.copy()
            # This feature is installed only with the legacy global IK velocity
            # constraint disabled. Restore that setting and all model limits.
            self._restore(seed, derivatives)
            try:
                self.robot.model.velocityLimit[self.v_indices] = np.minimum(
                    velocity_limits[self.v_indices], self.max_step / self.solver.dt)
                self.solver.enable_velocity_limits(True)
                result = self.solver.solve(True)
                if not self._valid(seed, bounded=True):
                    raise RuntimeError('Bounded IK retry violated its constraints')
                return result
            finally:
                self.solver.enable_velocity_limits(False)
                self.robot.model.velocityLimit[:] = velocity_limits
        except RuntimeError as error:
            self._restore(seed, derivatives)
            self.last['rejected'] = True
            self.last['error'] = str(error)
            self.counts['rejected'] += 1
            return None
        except Exception:
            self._restore(seed, derivatives)
            raise
