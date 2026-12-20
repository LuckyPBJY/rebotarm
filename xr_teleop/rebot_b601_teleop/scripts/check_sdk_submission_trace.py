#!/usr/bin/env python3
"""Offline SDK tracing and actual owner/dispatch tests with injected motors."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import csv

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from check_joint_probe_owner import Device, Clock, Writer, Geometry, ready, tick
from check_joint_identification import rig
from rebot_b601_teleop.sdk_submission_trace import (
    SDKSubmissionTrace, TraceProbeOwner, TRACE_FIELDS, TracedMotor,
)
from rebot_b601_teleop.joint_identification import ProbeSettings
from rebot_b601_teleop.joint_probe_owner import csv_header


class InjectedSDKError(RuntimeError):
    pass


class GroupError(RuntimeError):
    mit_send_failure = True

    def __init__(self, accepted):
        self.accepted_indices = accepted
        super().__init__('injected SDK group failure')


class Motor:
    def __init__(self, clock):
        self.clock = clock
        self.calls = []
        self.fail = None
        self.marker = object()

    def send_mit(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        self.clock.ns += 1000
        if self.fail is not None:
            error, self.fail = self.fail, None
            raise error
        return self.marker


class Group:
    def __init__(self, name, count, clock):
        self.num_joints = count
        self._jcfgs = [SimpleNamespace(name=name + str(i + 1), motor_id=i + 1,
                                       model='4340P' if name == 'arm' and i < 3 else '4310')
                       for i in range(count)]
        self._mm = {joint.name: Motor(clock) for joint in self._jcfgs}

    def send_mit(self, *values):
        accepted, errors = [], []
        for i, joint in enumerate(self._jcfgs):
            try:
                self._mm[joint.name].send_mit(*[float(v[i]) for v in values])
                accepted.append(i)
            except InjectedSDKError as error:
                errors.append(error)
        if errors:
            raise GroupError(accepted)


class Sink(Writer):
    def __init__(self):
        super().__init__()
        self.closed = False
        self.reject = False
        self.close_hook = None

    def submit(self, row):
        if self.reject:
            self.error = 'injected trace queue full'
            return False
        return super().submit(row)

    def close(self):
        if self.close_hook:
            self.close_hook()
        self.closed = True


class TracingDevice(Device):
    """Fake motors under the real interface send_mit method; no bus APIs."""
    NUM_ARM_JOINTS = 6

    def __init__(self, clock, controller):
        super().__init__(clock, controller)
        from rebot_b601_teleop import config as C
        self._arm = SimpleNamespace(arm=Group('arm', 6, clock), gripper=Group('gripper', 1, clock))
        self._enabled = True
        self.control_mode = 'mit'
        self.gripper_limits = (C.GRIPPER_COMMAND_MIN_RAD, C.GRIPPER_COMMAND_MAX_RAD)
        self._last_arm_mit_command = self.last_arm_mit_command
        self._gripper_last_cmd = self.last_gripper_mit_command.pos.copy()

    def send_mit(self, *args, **kwargs):
        from rebot_b601_teleop.interface.rebot_b601_dm_interface import RebotB601DMInterface
        try:
            return RebotB601DMInterface.send_mit(self, *args, **kwargs)
        finally:
            self.last_arm_mit_command = self._last_arm_mit_command
            # This is a perfect-following fixture, not a physical plant.
            for name, field in (('position', 'pos'), ('velocity', 'vel'), ('torque', 'tau')):
                setattr(self, name, getattr(self._last_arm_mit_command, field).copy())


def owner_fixture(directory):
    from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
    controller, _, _ = rig()
    clock = Clock()
    device = TracingDevice(clock, controller)
    writer, sink = Writer(), Sink()
    owner = TraceProbeOwner(device, controller, writer, Geometry(), ProbeSettings(),
                            trace_path=Path(directory) / 'sdk_submissions.csv',
                            trace_writer_factory=lambda *args, **kwargs: sink,
                            dispatch=HC._dispatch_mit, clock_ns=clock)
    return owner, clock, device, writer, sink


class Tests(unittest.TestCase):
    def test_install_and_detach_do_not_call_motors(self):
        clock = Clock()
        group = Group('arm', 6, clock)
        originals = dict(group._mm)
        trace = SDKSubmissionTrace(Sink(), clock_ns=clock)
        trace.install([('arm', group)])
        for name, motor in originals.items():
            self.assertIsInstance(group._mm[name], TracedMotor)
            self.assertIs(group._mm[name].marker, motor.marker)
            self.assertEqual(motor.calls, [])
        trace.detach()
        self.assertEqual(group._mm, originals)

    def test_exact_call_return_precision_and_immutable_row(self):
        clock, sink = Clock(), Sink()
        motor = Motor(clock)
        trace = SDKSubmissionTrace(sink, clock_ns=clock)
        wrapper = TracedMotor(motor, trace, 'arm', 2, 2, '4340P')
        values = (0.12345678901234566, -0.0, 33., 20., -6.123456789012345)
        self.assertIs(wrapper.send_mit(*values), motor.marker)
        self.assertEqual(motor.calls, [(values, {})])
        row = dict(zip(TRACE_FIELDS, sink.rows[0]))
        np.testing.assert_array_equal([float(row[n]) for n in ('position', 'velocity', 'kp', 'kd', 'torque')], values)
        self.assertEqual(row['host_call_end_ns'] - row['host_call_start_ns'], 1000)
        self.assertEqual(row['sdk_returned_success'], 1)
        wrapper.send_mit(0., 0., 0., 0., 0.)
        self.assertEqual(row['position'], format(values[0], '.17g'))

    def test_actual_async_csv_writer_preserves_arguments_and_time_integers(self):
        from rebot_b601_teleop.async_telemetry import AsyncTelemetry
        from rebot_b601_teleop.sdk_submission_trace import TRACE_HEADER
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.csv'
            sink = AsyncTelemetry(path, TRACE_HEADER, capacity=16)
            clock = Clock()
            trace = SDKSubmissionTrace(sink, clock_ns=clock)
            motor = Motor(clock)
            wrapper = TracedMotor(motor, trace, 'arm', 1, 1, '4340P')
            values = (0.12345678901234566, -0.0, 33., 20., -6.123456789012345)
            try:
                wrapper.send_mit(*values)
            finally:
                sink.close()
            self.assertIsNone(sink.error)
            self.assertEqual(sink.written, 1)
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            np.testing.assert_array_equal([float(row[n]) for n in ('position', 'velocity', 'kp', 'kd', 'torque')], values)
            self.assertEqual(int(row['host_call_start_ns']), 10_000_000_000)
            self.assertEqual(int(row['host_call_end_ns']), 10_000_001_000)

    def test_original_exception_is_not_swallowed_or_replaced(self):
        clock, sink = Clock(), Sink()
        motor = Motor(clock)
        error = InjectedSDKError('original motor SDK error')
        motor.fail = error
        trace = SDKSubmissionTrace(sink, clock_ns=clock)
        wrapper = TracedMotor(motor, trace, 'arm', 1, 1, '4340P')
        try:
            wrapper.send_mit(0., 0., 33., 20., 0.)
        except InjectedSDKError as caught:
            self.assertIs(caught, error)
        else:
            self.fail('SDK exception was swallowed')
        row = dict(zip(TRACE_FIELDS, sink.rows[0]))
        self.assertEqual(row['sdk_returned_success'], 0)
        self.assertEqual(row['exception_type'], 'InjectedSDKError')
        self.assertEqual(len(motor.calls), 1)

    def test_writer_failure_preserves_sdk_result_and_latches_diagnostic_fault(self):
        clock, sink = Clock(), Sink()
        sink.reject = True
        motor = Motor(clock)
        trace = SDKSubmissionTrace(sink, clock_ns=clock)
        wrapper = TracedMotor(motor, trace, 'arm', 1, 1, '4340P')
        self.assertIs(wrapper.send_mit(0., 0., 33., 20., 0.), motor.marker)
        self.assertIn('queue full', trace.error)
        self.assertEqual(trace.observed, 1)
        self.assertEqual(trace.enqueued, 0)
        motor.fail = error = InjectedSDKError('original failure survives trace failure')
        with self.assertRaises(InjectedSDKError) as caught:
            wrapper.send_mit(0., 0., 33., 20., 0.)
        self.assertIs(caught.exception, error)

    def test_unknown_signature_is_forwarded_and_marked_unknown(self):
        clock, sink = Clock(), Sink()
        motor = Motor(clock)
        trace = SDKSubmissionTrace(sink, clock_ns=clock)
        wrapper = TracedMotor(motor, trace, 'arm', 1, 1, '4340P')
        self.assertIs(wrapper.send_mit(position=1.), motor.marker)
        self.assertEqual(motor.calls, [((), {'position': 1.})])
        self.assertEqual(dict(zip(TRACE_FIELDS, sink.rows[0]))['arguments_known'], 0)
        self.assertIn('Unknown', trace.error)

    def test_diagnostic_clock_failure_cannot_prevent_or_mask_sdk_call(self):
        clock, sink = Clock(), Sink()
        motor = Motor(clock)
        def broken_clock():
            raise OSError('injected clock failure')
        trace = SDKSubmissionTrace(sink, clock_ns=broken_clock)
        wrapper = TracedMotor(motor, trace, 'arm', 1, 1, '4340P')
        self.assertIs(wrapper.send_mit(0., 0., 33., 20., 0.), motor.marker)
        self.assertEqual(len(motor.calls), 1)
        self.assertEqual(dict(zip(TRACE_FIELDS, sink.rows[0]))['host_call_time_known'], 0)
        motor.fail = error = InjectedSDKError('keep this exception')
        with self.assertRaises(InjectedSDKError) as caught:
            wrapper.send_mit(0., 0., 33., 20., 0.)
        self.assertIs(caught.exception, error)

    def test_nested_install_rejected_before_other_mappings_change(self):
        clock = Clock()
        arm, grip = Group('arm', 6, clock), Group('gripper', 1, clock)
        first, second = SDKSubmissionTrace(Sink()), SDKSubmissionTrace(Sink())
        first.install([('gripper', grip)])
        before = dict(arm._mm)
        with self.assertRaisesRegex(ValueError, 'nested'):
            second.install([('arm', arm), ('gripper', grip)])
        self.assertEqual(arm._mm, before)

    def test_real_owner_interface_dispatch_trace_and_partial_retry(self):
        with TemporaryDirectory() as directory:
            owner, clock, device, writer, sink = owner_fixture(directory)
            self.assertEqual(owner.sdk_trace.observed, 0)
            self.assertFalse(owner.enabled)
            ready(owner, clock)
            owner.request('START')
            tick(owner, clock, 5)
            self.assertEqual(owner.phase, 'sampling')
            before = len(sink.rows)
            # J2 fails once. The real interface continues later arm/gripper
            # calls, then the real shared dispatcher sends supported recovery.
            device._arm.arm._mm['arm2']._original_motor.fail = InjectedSDKError('partial frame')
            tick(owner, clock)
            events = [dict(zip(TRACE_FIELDS, row)) for row in sink.rows[before:]]
            self.assertEqual(len(events), 14)
            self.assertEqual([e['group'] for e in events], ['arm'] * 6 + ['gripper'] + ['arm'] * 6 + ['gripper'])
            self.assertEqual(sum(not e['sdk_returned_success'] for e in events), 1)
            self.assertEqual(events[1]['joint'], 2)
            self.assertEqual(owner.phase, 'fault_hold')
            self.assertEqual(device.closes, 0)
            self.assertTrue(owner.history.fault)
            self.assertTrue(owner.history.final_accepted.all())
            row = dict(zip(csv_header(owner.extra_csv_columns).strip().split(','), writer.rows[-1]))
            self.assertEqual(row['sdk_fault'], 1)
            self.assertEqual(row['sdk_trace_events_observed'], len(sink.rows))
            np.testing.assert_array_equal(owner.command.vel, np.zeros(6))

    def test_trace_fault_uses_supported_hold_and_release_disables_before_close(self):
        with TemporaryDirectory() as directory:
            owner, clock, device, writer, sink = owner_fixture(directory)
            ready(owner, clock)
            sink.reject = True
            tick(owner, clock, 2)
            self.assertEqual(owner.phase, 'fault_hold')
            self.assertIn('sdk_trace_recording_fault', owner.reason)
            self.assertEqual(device.closes, 0)
            self.assertTrue(owner.enabled)
            np.testing.assert_array_equal(owner.command.vel, np.zeros(6))
            sink.close_hook = lambda: self.assertEqual(device.closes, 1)
            owner.request('START')
            owner.request('RELEASE')
            tick(owner, clock)
            self.assertTrue(owner.released)
            self.assertTrue(sink.closed)
            self.assertTrue(all(not isinstance(m, TracedMotor) for m in device._arm.arm._mm.values()))

    def test_dead_writer_before_enable_cannot_enable_motors(self):
        with TemporaryDirectory() as directory:
            owner, clock, device, writer, sink = owner_fixture(directory)
            sink.error = 'injected dead trace writer'
            owner.request('ENABLE')
            tick(owner, clock)
            self.assertFalse(owner.enabled)
            self.assertEqual(device.enables, 0)
            self.assertEqual(owner.sdk_trace.observed, 0)

    def test_disable_failure_remains_terminal_unknown_without_later_sdk_calls(self):
        with TemporaryDirectory() as directory:
            owner, clock, device, writer, sink = owner_fixture(directory)
            ready(owner, clock)
            def broken_close():
                raise BrokenPipeError('injected removed serial port')
            device.close = broken_close
            owner.request('RELEASE')
            tick(owner, clock)
            self.assertTrue(owner.release_failed)
            self.assertFalse(owner.released)
            self.assertIsNone(owner.motor_enable_status)
            calls = sum(len(m.calls) for m in device._arm.arm._mm.values())
            owner.request('ENABLE')
            owner.request('START')
            tick(owner, clock, 3)
            self.assertEqual(sum(len(m.calls) for m in device._arm.arm._mm.values()), calls)
            self.assertTrue(sink.closed)


if __name__ == '__main__':
    unittest.main(verbosity=2)
