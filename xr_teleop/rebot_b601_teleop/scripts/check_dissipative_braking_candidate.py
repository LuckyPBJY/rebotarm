#!/usr/bin/env python3
"""Offline candidate contract checks; no hardware interfaces."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.modal_velocity_feedback import ModalVelocityFeedback
from rebot_b601_teleop.dissipative_braking_candidate import DissipativeBrakingCandidate


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)

    def fixture(self, measured=(-.1, 0., 0.), filtered=(-.01, 0., 0.), cap=3.):
        baseline = ModalVelocityFeedback(self.model, torque_limit=cap)
        candidate = DissipativeBrakingCandidate(baseline)
        q = np.array([0., -.25, -.8, .4, 0., 0.])
        v = np.r_[measured, np.zeros(3)]
        candidate.prepare(q, v, np.full(6, 33.), np.full(6, 20.), .02)
        self.assertIsNone(baseline.fault)
        # Closed-form torque direction fixture after the real prepare path.
        baseline.matrix = np.eye(3)
        baseline.filtered_velocity = np.r_[filtered, np.zeros(3)]
        return candidate, q, v

    def test_braking_is_not_suppressed_by_filtered_wrong_direction(self):
        c, q, v = self.fixture()
        ref = np.array([-.03, 0., 0., 0., 0., 0.])
        np.testing.assert_array_equal(c.baseline.torque(ref), np.zeros(6))
        result = c.torque(ref)
        self.assertTrue(c.full_brake_selected)
        self.assertAlmostEqual(result[0], .07)
        self.assertLess(c.power_upper_bound_w, 0.)
        np.testing.assert_array_equal(c.baseline.matrix, np.eye(3))

    def test_acceleration_assistance_retains_original_filter(self):
        c, q, v = self.fixture(measured=(-.01, 0., 0.), filtered=(0., 0., 0.))
        ref = np.array([-.03, 0., 0., 0., 0., 0.])
        expected = c.baseline.torque(ref).copy()
        np.testing.assert_array_equal(c.torque(ref), expected)
        self.assertFalse(c.full_brake_selected)

    def test_velocity_zero_codes_cannot_select_extra_braking(self):
        zero = (-10. / 4095.,) * 3
        c, q, v = self.fixture(measured=zero, filtered=(0., 0., 0.))
        expected = c.baseline.torque(np.zeros(6)).copy()
        np.testing.assert_array_equal(c.torque(np.zeros(6)), expected)
        self.assertFalse(c.full_brake_selected)

    def test_existing_torque_limit_and_velocity_box_corner_power(self):
        c, q, v = self.fixture(cap=.05)
        result = c.torque(np.r_[-.03, np.zeros(5)])
        self.assertAlmostEqual(result[0], .05)
        import itertools
        for signs in itertools.product((-1., 1.), repeat=3):
            possible_velocity = v[:3] + c.uncertainty * signs
            self.assertLessEqual(float(result[:3] @ possible_velocity), 1e-12)

    def test_prepare_is_consumed_once_and_faults_cannot_activate_candidate(self):
        c, q, v = self.fixture()
        ref = np.r_[-.03, np.zeros(5)]
        self.assertGreater(c.torque(ref)[0], 0.)
        np.testing.assert_array_equal(c.torque(ref), c.baseline.torque(ref))
        self.assertFalse(c.full_brake_selected)
        bad = v.copy()
        bad[0] = np.nan
        c.prepare(q, bad, np.full(6, 33.), np.full(6, 20.), .02)
        c.torque(ref)
        self.assertIsNotNone(c.fault)
        self.assertFalse(c.full_brake_selected)

    def test_native_inputs_and_reference_are_not_modified(self):
        c, q, v = self.fixture()
        original_q, original_v = q.copy(), v.copy()
        ref = np.r_[-.03, np.zeros(5)]
        original_ref = ref.copy()
        c.torque(ref)
        np.testing.assert_array_equal(q, original_q)
        np.testing.assert_array_equal(v, original_v)
        np.testing.assert_array_equal(ref, original_ref)

    def test_invalid_uncertainty_rejected_and_reset_clears_freshness(self):
        baseline = ModalVelocityFeedback(self.model)
        with self.assertRaises(ValueError):
            DissipativeBrakingCandidate(baseline, velocity_code_uncertainty=-1.)
        c, q, v = self.fixture()
        c.reset()
        c.torque(np.zeros(6))
        self.assertFalse(c.full_brake_selected)
        self.assertIsNone(c.power_upper_bound_w)

    def test_trial_owner_selects_only_J3_and_preserves_speed_stop(self):
        from tempfile import TemporaryDirectory
        from check_joint_identification import rig
        from check_joint_probe_owner import Clock, Writer, Geometry, ready, tick
        from check_sdk_submission_trace import TracingDevice, Sink
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        from rebot_b601_teleop.joint_identification import ProbeSettings
        import run_dissipative_braking_trial as trial
        with TemporaryDirectory() as directory:
            trial.TRACE_PATH = Path(directory) / 'trace.csv'
            trial.TRACE_REVIEW = Path(directory) / 'review.json'
            trial.TRACE_REVIEW.write_text('{}')
            controller, _, _ = rig()
            controller.velocity_feedback = DissipativeBrakingCandidate(ModalVelocityFeedback(self.model))
            before = {name: getattr(controller, name).copy() for name in ('kp', 'kd', 'ki')}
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
            self.assertEqual(owner.snapshot['planned_legs'], 8)
            device.velocity[2] = -.25
            tick(owner, clock)
            self.assertEqual(owner.phase, 'fault_hold')
            self.assertEqual(owner.reason, 'measured_speed')
            self.assertEqual(device.closes, 0)
            self.assertTrue(owner.enabled)
            np.testing.assert_array_equal(owner.command.vel, np.zeros(6))
            for name, value in before.items():
                np.testing.assert_array_equal(getattr(controller, name), value)
            owner.request('RELEASE')
            tick(owner, clock)
            self.assertTrue(owner.released)


if __name__ == '__main__':
    unittest.main(verbosity=2)
