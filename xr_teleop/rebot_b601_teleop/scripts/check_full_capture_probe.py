#!/usr/bin/env python3
"""Device-free full-capture guard and completion checks."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from check_joint_identification import rig
from check_joint_probe_owner import Clock, Writer, Geometry
from check_sdk_submission_trace import TracingDevice, Sink
from check_dense_feedback_probe import tick, ready, fixture as baseline_fixture
from rebot_b601_teleop.full_capture_probe import FullCaptureOwner
from rebot_b601_teleop.joint_identification import ProbeSettings
from rebot_b601_teleop import config as C


def fixture(folder):
    from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
    c, _, _ = rig(); clock = Clock(); device = TracingDevice(clock, c)
    raw, trace, observations = Writer(), Sink(), Sink()
    def wait(seconds): clock.ns += round(seconds * 1e9)
    owner = FullCaptureOwner(device, c, raw, Geometry(), ProbeSettings(),
        trace_path=Path(folder) / 'trace.csv', trace_writer_factory=lambda *a, **k: trace,
        observation_path=Path(folder) / 'observations.csv',
        observation_writer_factory=lambda *a, **k: observations,
        midpoint_wait=wait, dispatch=HC._dispatch_mit, clock_ns=clock)
    owner._test_deadline = clock.ns
    return owner, clock, device, raw, trace, observations


def start(o, t):
    ready(o, t); o.request('START'); tick(o, t, 4)
    if o.phase != 'sampling': raise AssertionError((o.phase, o.reason))


class Checks(unittest.TestCase):
    def test_speed_at_control_frame_records_and_continues(self):
        with TemporaryDirectory() as d:
            o,t,dev,*_=fixture(d);start(o,t);dev.velocity[2]=.3;tick(o,t)
            self.assertFalse(o.stop_latched);self.assertIsNone(o.probe.stop_reason)
            self.assertGreater(o.probe.speed_diagnostic_control_frames,0)
            self.assertEqual(o.phase,'sampling');self.assertEqual(dev.enables,1)

    def test_intermediate_speed_records_without_extra_disable_or_enable(self):
        with TemporaryDirectory() as d:
            o,t,dev,*_=fixture(d);start(o,t);wait=o.midpoint_wait
            def spike(seconds):wait(seconds);dev.velocity[2]=.3
            o.midpoint_wait=spike;tick(o,t)
            self.assertFalse(o.stop_latched);self.assertGreater(o.speed_diagnostic_native_events,0)
            self.assertEqual(dev.closes,0);self.assertEqual(dev.enables,1)

    def test_simultaneous_speed_and_torque_fault_still_holds(self):
        with TemporaryDirectory() as d:
            o,t,dev,*_=fixture(d);start(o,t);wait=o.midpoint_wait
            def spike(seconds):wait(seconds);dev.velocity[2]=.3;dev.torque[2]=25.
            o.midpoint_wait=spike;tick(o,t)
            self.assertEqual(o.reason,'measured_torque');self.assertEqual(o.phase,'fault_hold')
            self.assertEqual(dev.closes,0)

    def test_simultaneous_speed_and_physical_bound_still_holds(self):
        with TemporaryDirectory() as d:
            o,t,dev,*_=fixture(d);start(o,t);wait=o.midpoint_wait
            def spike(seconds):wait(seconds);dev.velocity[2]=.3;dev.position[2]=C.ARM_UPPER[2]+.01
            o.midpoint_wait=spike;tick(o,t)
            self.assertEqual(o.reason,'physical_joint_bound');self.assertEqual(o.phase,'fault_hold')

    def test_all_eight_reference_legs_finish_in_perfect_tracking_fixture(self):
        with TemporaryDirectory() as d:
            o,t,dev,raw,*_=fixture(d);start(o,t)
            for _ in range(8000):
                tick(o,t)
                if o.phase in ('complete_hold','fault_hold'):break
            self.assertEqual((o.phase,o.reason),('complete_hold','complete'))
            self.assertEqual(o.probe.index,8);self.assertEqual(o.snapshot['planned_legs'],8)
            self.assertTrue(all(leg.joint==2 for leg in o.probe.legs));self.assertGreater(len(raw.rows),2000)

    def test_operator_stop_keeps_support_and_release_retains_priority(self):
        with TemporaryDirectory() as d:
            o,t,dev,*_=fixture(d);start(o,t);o.request('STOP');tick(o,t)
            self.assertEqual(o.phase,'fault_hold');self.assertEqual(dev.closes,0)
            o.request('RELEASE');tick(o,t)
            self.assertTrue(o.released);self.assertEqual(dev.closes,1)

    def test_original_dense_owner_still_stops_at_original_speed_threshold(self):
        with TemporaryDirectory() as d:
            o,t,dev,*_=baseline_fixture(d);start(o,t);wait=o.midpoint_wait
            def spike(seconds):wait(seconds);dev.velocity[2]=.3
            o.midpoint_wait=spike;tick(o,t)
            self.assertEqual(o.reason,'measured_speed')


if __name__=='__main__':unittest.main(verbosity=2)
