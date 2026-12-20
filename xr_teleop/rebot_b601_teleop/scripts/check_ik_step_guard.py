#!/usr/bin/env python3
"""IK rollback, native-constraint and real-controller-path offline regressions."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.ik_step_guard import IKStepGuard


def fake(steps):
    robot = SimpleNamespace(
        model=SimpleNamespace(joints=[SimpleNamespace(idx_q=0, idx_v=0)],
                              getJointId=lambda name: 0, velocityLimit=np.array([50.])),
        state=SimpleNamespace(q=np.array([-.5]), qd=np.array([.02]), qdd=np.array([.1])),
        update_kinematics=lambda: None)
    calls = []
    limits = []
    def solve(integrate):
        calls.append((robot.state.q.copy(), robot.state.qd.copy(), robot.model.velocityLimit.copy()))
        step = steps[len(calls) - 1]
        robot.state.q += .2
        robot.state.qd[:] = 999.
        if isinstance(step, Exception):
            raise step
        robot.state.q[:] = calls[-1][0] + step
        return 'solved'
    solver = SimpleNamespace(solve=solve, dt=.02, enable_velocity_limits=limits.append)
    return IKStepGuard(solver, robot, ['a'], [-1.], [0.], .05), calls, limits


class Tests(unittest.TestCase):
    def test_normal_solve_is_identical_and_does_not_enable_constraints(self):
        guard, calls, limits = fake([.01])
        self.assertEqual(guard.solve(True), 'solved')
        np.testing.assert_allclose(guard.robot.state.q, [-.49])
        self.assertEqual(len(calls), 1)
        self.assertEqual(limits, [])
        self.assertEqual(guard.counts, dict(normal=1, retried=0, rejected=0))

    def test_retry_restores_seed_and_derivatives_and_model_settings(self):
        guard, calls, limits = fake([.2, .04])
        guard.solve(True)
        self.assertEqual(len(calls), 2)
        np.testing.assert_allclose(calls[1][0], calls[0][0])
        np.testing.assert_allclose(calls[1][1], calls[0][1])
        np.testing.assert_allclose(calls[1][2], [2.5])
        np.testing.assert_allclose(guard.robot.model.velocityLimit, [50.])
        self.assertEqual(limits, [True, False])
        self.assertTrue(guard.last['retried'])
        self.assertFalse(guard.last['rejected'])

    def test_solver_failure_rolls_back_all_state(self):
        guard, _, _ = fake([RuntimeError('QP failed')])
        guard.solve(True)
        np.testing.assert_allclose(guard.robot.state.q, [-.5])
        np.testing.assert_allclose(guard.robot.state.qd, [.02])
        np.testing.assert_allclose(guard.robot.state.qdd, [.1])
        self.assertTrue(guard.last['rejected'])
        self.assertEqual(guard.counts['rejected'], 1)

    def test_nonfinite_and_joint_bound_failures_do_not_publish(self):
        for step in (np.nan, np.inf, 2.):
            guard, _, _ = fake([step])
            guard.solve(True)
            np.testing.assert_allclose(guard.robot.state.q, [-.5])
            self.assertTrue(guard.last['rejected'])

    def test_retry_failure_and_violated_constraint_restore_state_and_limits(self):
        for second in (RuntimeError('retry failed'), .2, np.nan):
            guard, _, limits = fake([.2, second])
            guard.solve(True)
            np.testing.assert_allclose(guard.robot.state.q, [-.5])
            np.testing.assert_allclose(guard.robot.state.qd, [.02])
            np.testing.assert_allclose(guard.robot.model.velocityLimit, [50.])
            self.assertEqual(limits, [True, False])
            self.assertTrue(guard.last['rejected'])

    def test_unexpected_exception_restores_state_and_propagates(self):
        for steps in ([ValueError('unexpected')], [.2, ValueError('unexpected')]):
            guard, _, _ = fake(steps)
            with self.assertRaises(ValueError):
                guard.solve(True)
            np.testing.assert_allclose(guard.robot.state.q, [-.5])
            np.testing.assert_allclose(guard.robot.state.qd, [.02])
            np.testing.assert_allclose(guard.robot.model.velocityLimit, [50.])

    def test_invalid_dt_and_seed_fail_before_solver(self):
        for dt in (0., -.1, np.nan):
            guard, calls, _ = fake([0.])
            guard.dt = dt
            with self.assertRaises(ValueError):
                guard.solve(True)
            self.assertEqual(calls, [])
        guard, calls, _ = fake([0.])
        guard.robot.state.q[:] = np.nan
        with self.assertRaises(ValueError):
            guard.solve(True)
        self.assertEqual(calls, [])

    def test_native_placo_reproduces_recorded_outlier_and_bounds_retry(self):
        from replay_ik_step_guard import build
        import meshcat.transformations as tf
        robot, solver, task, guard = build()
        seed = np.array([.18098367750644684, -.43885156512260437, 0.,
                         -1.5760085582733154, -.008921686559915543, -.2571101486682892])
        robot.state.q[guard.q_indices] = seed
        robot.update_kinematics()
        goal = tf.quaternion_matrix([.8177986741065979, -.0538962297141552,
                                     -.5729623436927795, .003824913175776601])
        goal[:3, 3] = [.27634820342063904, .050867773592472076, .251365602016449]
        task.T_world_frame = goal
        guard.solve(True)
        self.assertGreater(np.degrees(guard.last['raw_max_step_rad']), 8.)
        self.assertTrue(guard.last['retried'])
        self.assertFalse(guard.last['rejected'])
        self.assertLessEqual(abs(robot.state.q[guard.q_indices] - seed).max(), guard.max_step + 1e-7)

    def test_base_ik_failure_path_publishes_rolled_back_seed(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        from rebot_b601_teleop.safety import ReturnToZeroMixin
        guard, _, _ = fake([RuntimeError('QP failed')])
        # Call the production wrapper without constructing any devices. The
        # upstream stub invokes the same solver entry used by BaseTeleopController.
        shim = HC.__new__(HC)
        shim.__dict__.update(dict(_pre_ik_update=lambda: None, _sample_xr_health=lambda: None,
            solver=guard, placo_robot=guard.robot, _ik_step_guard_enabled=True,
            _joint_idx={'a': 0}, effector_control_mode={'right_arm': 'position'},
            effector_task={'right_arm': SimpleNamespace(target_world=np.array([1., 2., 3.]))}))
        with patch.object(ReturnToZeroMixin, '_update_ik', lambda self: self.solver.solve(True)), \
             patch('rebot_b601_teleop.hardware_controller.config.ARM_JOINT_NAMES', ['a']):
            HC._update_ik(shim)
        np.testing.assert_allclose(shim._ik_joint_target, [-.5])
        self.assertEqual(shim._ik_guard_diagnostic['reject_total'], 1)

    def test_episode_metadata_identifies_the_enabled_candidates(self):
        import json
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        from rebot_b601_teleop.recorder import RecordingMixin
        shim = HC.__new__(HC)
        shim._ik_step_guard_enabled = True
        shim.max_joint_step_rad = .05
        shim._ik_guard_diagnostic = dict(retry_total=2, reject_total=1)
        shim.joint_controller = SimpleNamespace(continuous_limit_guard=True)
        with patch.object(RecordingMixin, '_live_controller_json', return_value='{"kp":[33]}'):
            info = json.loads(shim._live_controller_json())
        self.assertEqual(info['kp'], [33])
        self.assertTrue(info['continuous_limit_guard'])
        self.assertTrue(info['ik_step_guard']['enabled'])
        self.assertEqual(info['ik_step_guard']['diagnostic']['retry_total'], 2)

    def test_invalid_configuration_fails_before_hardware_construction(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        from xrobotoolkit_teleop.common.base_hardware_teleop_controller import HardwareTeleopController
        for step in (0., -1., np.nan):
            with patch.object(HardwareTeleopController, '__init__') as upstream:
                with self.assertRaises(ValueError):
                    HC(ik_step_guard=True, max_joint_step_deg=step)
                upstream.assert_not_called()


if __name__ == '__main__':
    unittest.main(verbosity=2)
