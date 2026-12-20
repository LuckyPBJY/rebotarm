#!/usr/bin/env python3
"""Offline nominal-budget and command-power checks; never physical approval."""
from pathlib import Path
import itertools
import sys
import unittest

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.modal_velocity_feedback import ModalVelocityFeedback
from rebot_b601_teleop.dissipative_braking_candidate import DissipativeBrakingCandidate
from rebot_b601_teleop.budget_braking_candidate import BudgetBrakingCandidate


Q = np.radians([0., -13., -43., 23., -4., -1.])


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)

    def pair(self, v=None, cap=3.):
        v = np.r_[0., 0., -.12, 0., 0., 0.] if v is None else v
        old = DissipativeBrakingCandidate(ModalVelocityFeedback(self.model, torque_limit=cap))
        new = BudgetBrakingCandidate(ModalVelocityFeedback(self.model, torque_limit=cap))
        for candidate in (old, new):
            candidate.prepare(Q, v, np.full(6, 33.), np.full(6, 20.), .02)
        return old, new, v

    def test_extra_brake_uses_existing_budget_and_dissipates_at_every_box_corner(self):
        old, new, v = self.pair()
        ref = np.r_[0., 0., -.02, 0., 0., 0.]
        prior, result = old.torque(ref), new.torque(ref)
        self.assertTrue(new.budget_selected)
        self.assertGreater(result[2], prior[2])
        for signs in itertools.product((-1., 1.), repeat=3):
            possible = v[:3] + new.uncertainty * signs
            self.assertLess(float(result[:3] @ possible), 0.)
            self.assertLess(float((result - prior)[:3] @ possible), 0.)

    def test_nominal_inertia_step_gain_cap_and_psd_order_across_poses(self):
        rng = np.random.default_rng(24)
        for _ in range(80):
            q = rng.uniform(C.ARM_LOWER, C.ARM_UPPER)
            dt = rng.choice([.01, .02, .04, .06])
            kp = rng.choice([10., 33., 100.])
            new = BudgetBrakingCandidate(ModalVelocityFeedback(self.model))
            new.prepare(q, np.zeros(6), np.full(6, kp), np.full(6, 20.), dt)
            self.assertIsNone(new.fault)
            B, M = new.budget_matrix, new.nominal_mass
            self.assertGreaterEqual(np.linalg.eigvalsh(B).min(), -1e-10)
            self.assertLessEqual(np.linalg.eigvalsh(B).max(), 5. + 1e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(.25 * M / dt - B).min(), -1e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(B - new.baseline.matrix).min(), -1e-10)

    def test_acceleration_and_zero_codes_retain_existing_law(self):
        for velocity, reference in ((-.01, -.03), (-10. / 4095., 0.)):
            old, new, v = self.pair(np.r_[0., 0., velocity, 0., 0., 0.])
            ref = np.r_[0., 0., reference, 0., 0., 0.]
            np.testing.assert_array_equal(new.torque(ref), old.torque(ref))
            self.assertFalse(new.budget_selected)

    def test_torque_limit_is_preserved(self):
        old, new, v = self.pair(cap=.05)
        result = new.torque(np.zeros(6))
        self.assertLessEqual(abs(result).max(), .05 + 1e-12)

    def test_stale_prepare_does_not_spend_budget_again(self):
        old, new, v = self.pair()
        ref = np.r_[0., 0., -.02, 0., 0., 0.]
        new.torque(ref)
        np.testing.assert_array_equal(new.torque(ref), new.baseline.torque(ref))
        self.assertFalse(new.budget_selected)

    def test_fault_latches_until_reset_and_inputs_are_unchanged(self):
        old, new, v = self.pair()
        q, velocity = Q.copy(), v.copy()
        bad = q.copy()
        bad[2] = np.nan
        new.prepare(bad, velocity, np.full(6, 33.), np.full(6, 20.), .02)
        self.assertIsNotNone(new.fault)
        new.torque(np.zeros(6))
        self.assertFalse(new.budget_selected)
        np.testing.assert_array_equal(q, Q)
        np.testing.assert_array_equal(velocity, v)
        new.reset()
        self.assertIsNone(new.fault)
        np.testing.assert_array_equal(new.budget_matrix, np.zeros((3, 3)))

    def test_actual_trial_owner_retains_friction_gains_and_speed_guard(self):
        from tempfile import TemporaryDirectory
        from check_joint_identification import rig
        from check_joint_probe_owner import Clock, Writer, Geometry, ready, tick
        from check_sdk_submission_trace import TracingDevice, Sink
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        from rebot_b601_teleop.joint_identification import ProbeSettings
        import run_budget_braking_trial as trial
        with TemporaryDirectory() as directory:
            trial.TRACE_PATH = Path(directory) / 'trace.csv'
            trial.TRACE_REVIEW = Path(directory) / 'review.json'
            trial.TRACE_REVIEW.write_text('{}')
            controller, _, _ = rig()
            controller.velocity_feedback = BudgetBrakingCandidate(ModalVelocityFeedback(self.model))
            before = {name: getattr(controller, name).copy() for name in ('kp', 'kd', 'ki')}
            friction = controller.motion_friction
            clock = Clock()
            device = TracingDevice(clock, controller)
            sink = Sink()
            owner = trial.Owner(device, controller, Writer(), Geometry(), ProbeSettings(),
                                dispatch=HC._dispatch_mit, clock_ns=clock,
                                trace_writer_factory=lambda *args, **kwargs: sink)
            ready(owner, clock)
            owner.request('START')
            tick(owner, clock, 3)
            self.assertEqual(len(owner.probe.legs), 8)
            self.assertTrue(all(leg.joint == 2 for leg in owner.probe.legs))
            device.velocity[2] = -.25
            tick(owner, clock)
            self.assertEqual(owner.phase, 'fault_hold')
            self.assertEqual(owner.reason, 'measured_speed')
            self.assertTrue(owner.enabled)
            self.assertEqual(device.closes, 0)
            self.assertIs(controller.motion_friction, friction)
            np.testing.assert_array_equal(owner.command.vel, np.zeros(6))
            for name, value in before.items():
                np.testing.assert_array_equal(getattr(controller, name), value)
            owner.request('RELEASE')
            tick(owner, clock)
            self.assertTrue(owner.released)


if __name__ == '__main__':
    unittest.main(verbosity=2)
