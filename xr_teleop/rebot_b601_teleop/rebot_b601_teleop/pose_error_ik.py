"""Opt-in task-error IK with a stationary fixed point and transactional solves.

Unconditional manipulability gradients can move a nonredundant arm even when
its requested pose is already satisfied. This candidate scales their weight
with squared pose error, reaching zero at the target, regularizes joint
velocity, and accepts only steps reducing the actual nonlinear pose error.
It neither reads buttons nor caps the total requested movement.
"""
import numpy as np
import pinocchio as pin

DEFAULT_REGULARIZATION = .001
DEFAULT_SECONDARY_WEIGHT = .03
DEFAULT_SECONDARY_ERROR_SCALE = .05


class PoseErrorIK:
    def __init__(self, solver, robot, task, joint_names, lower, upper,
                 manipulability_tasks=(), regularization=DEFAULT_REGULARIZATION, frame_name='gripper_tcp',
                 near_regularization=None, error_scale=.02,
                 secondary_weight=DEFAULT_SECONDARY_WEIGHT,
                 secondary_error_scale=DEFAULT_SECONDARY_ERROR_SCALE):
        self.solver = solver
        self.robot = robot
        self.task = task
        self.frame_name = frame_name
        self.indices = np.array([robot.model.joints[robot.model.getJointId(n)].idx_q
                                 for n in joint_names])
        self.lower = np.asarray(lower, float).copy()
        self.upper = np.asarray(upper, float).copy()
        self.regularization = float(regularization)
        self.near_regularization = float(regularization if near_regularization is None else near_regularization)
        self.error_scale = float(error_scale)
        self.secondary_weight = float(secondary_weight)
        self.secondary_error_scale = float(secondary_error_scale)
        if (self.lower.shape != self.indices.shape or self.upper.shape != self.indices.shape
                or not np.isfinite(np.r_[self.lower,self.upper,self.regularization,
                                         self.near_regularization,self.error_scale,
                                         self.secondary_weight,self.secondary_error_scale]).all()
                or np.any(self.lower >= self.upper) or self.regularization <= 0
                or self.near_regularization < self.regularization or self.error_scale <= 0
                or self.secondary_weight < 0 or self.secondary_error_scale <= 0):
            raise ValueError('Invalid pose-error IK configuration')
        self.secondary_tasks = tuple(manipulability_tasks)
        if not self.secondary_weight:
            for secondary in self.secondary_tasks:
                solver.remove_task(secondary)
        solver.problem.regularization = self.regularization
        self.last = {}
        self.counts = dict(accepted=0, backtracked=0, rejected=0, stationary=0)

    def __getattr__(self, name):
        return getattr(self.solver, name)

    @property
    def dt(self):
        return self.solver.dt

    @dt.setter
    def dt(self, value):
        self.solver.dt = value

    def _pose(self):
        return np.asarray(self.robot.get_T_world_frame(self.frame_name), float)

    def _cost(self, goal):
        current = self._pose()
        linear = current[:3, 3] - goal[:3, 3]
        angular = pin.log3(current[:3, :3].T @ goal[:3, :3])
        return float(linear @ linear + angular @ angular)

    def _restore(self, seed):
        self.robot.state.q = seed.copy()
        self.robot.state.qd[:] = 0.
        self.robot.state.qdd[:] = 0.
        self.robot.update_kinematics()

    def solve(self, integrate=True):
        if not integrate:
            raise ValueError('Pose-error IK requires an integrating solve')
        seed = np.asarray(self.robot.state.q).copy()
        goal = np.asarray(self.task.T_world_frame, float).copy()
        if (not np.isfinite(seed).all() or goal.shape != (4, 4)
                or not np.isfinite(goal).all() or not np.isfinite(self.dt) or self.dt <= 0):
            raise ValueError('Nonfinite pose-error IK input')
        self.robot.update_kinematics()
        before = self._cost(goal)
        damping = self.regularization + (self.near_regularization-self.regularization) * np.exp(
            -before/self.error_scale**2)
        self.solver.problem.regularization = float(damping)
        secondary_gain = (0. if before <= 1e-24 else
            self.secondary_weight * before / (before+self.secondary_error_scale**2))
        if self.secondary_weight:
            for task in self.secondary_tasks:
                task.configure(task.name, 'soft', float(secondary_gain))
        self.last = dict(cost_before=before, cost_after=before, step_rad=0.,
                         backtracks=0, rejected=False, error='', regularization=float(damping),
                         secondary_weight=float(secondary_gain))
        # Numerical equality only, not a teleoperation movement deadband.
        if before <= 1e-24:
            self._restore(seed)
            self.counts['stationary'] += 1
            return None
        try:
            result = self.solver.solve(True)
            candidate = np.asarray(self.robot.state.q).copy()
            arm = candidate[self.indices]
            if (not np.isfinite(candidate).all() or np.any(arm < self.lower-1e-7)
                    or np.any(arm > self.upper+1e-7)):
                raise RuntimeError('Invalid pose-error IK result')
            self.robot.update_kinematics()
            after = self._cost(goal)
            for attempt in range(9):
                if np.isfinite(after) and after <= before + 1e-24:
                    self.last.update(cost_after=after, step_rad=float(np.max(abs(
                        np.asarray(self.robot.state.q)[self.indices]-seed[self.indices]))),
                        backtracks=attempt)
                    self.counts['accepted'] += 1
                    self.counts['backtracked'] += int(attempt > 0)
                    # Derivatives must match an accepted shortened step too.
                    if attempt:
                        self.robot.state.qd[:] = 0.
                        self.robot.state.qdd[:] = 0.
                    return result
                self._restore(seed)
                # Only the six scalar arm joints are integrated; preserve the
                # floating base and finger states exactly.
                self.robot.state.q[self.indices] = seed[self.indices] + (
                    candidate[self.indices]-seed[self.indices]) * 2.**(-attempt-1)
                self.robot.update_kinematics()
                after = self._cost(goal)
            raise RuntimeError('IK step did not reduce pose error')
        except Exception as error:
            self._restore(seed)
            self.last.update(rejected=True, error=str(error))
            self.counts['rejected'] += 1
            return None

    def describe(self):
        return dict(type='regularized_pose_error_descent', regularization=self.regularization,
                    near_regularization=self.near_regularization, error_scale=self.error_scale,
                    secondary_weight=self.secondary_weight, secondary_error_scale=self.secondary_error_scale,
                    unconditional_manipulability=False, additional_amplitude_limit=False,
                    uses_buttons=False, counts=self.counts.copy(), last=self.last.copy())
