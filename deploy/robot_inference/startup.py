"""Disabled-state MIT initialization; never enables or stores motor parameters."""
from pathlib import Path
import os
import time

import numpy as np


def restore_disabled_mit(device):
    """Caller owns an exclusive connection. Read every axis before any write."""
    result = dict(before={}, after={}, enabled=False, stored_parameters=False)
    def disabled():
        device.read_state()
        frame = device.last_feedback_frame
        if (frame is None or not frame.complete or not np.all(frame.valid) or not np.all(frame.fresh)
                or np.any(frame.motor_status != 0) or not np.isfinite(frame.velocity).all()
                or np.max(abs(frame.velocity[:6])) > .03):
            raise RuntimeError('MIT initialization requires fresh disabled stationary feedback')
    disabled()
    for name, motor in device._arm._motor_map.items():
        disabled()
        value = motor.get_register_u32(10, 500)
        result['before'][name] = value
        if value not in (1, 2):
            raise RuntimeError(f'Unexpected CTRL_MODE {name}={value}; no mode writes attempted')
    from rebot_b601_teleop import config as C
    tmax = device._arm._motor_map['gripper'].get_register_f32(23, 500)
    if not np.isfinite(tmax) or abs(tmax-C.GRIPPER_TMAX) >= .05:
        raise RuntimeError('Gripper TMAX differs; initialization will not change it')
    result['gripper_tmax'] = tmax
    for name, motor in device._arm._motor_map.items():
        disabled()
        if result['before'][name] != 1:
            motor.write_register_u32(10, 1)
        result['after'][name] = motor.get_register_u32(10, 500)
        if result['after'][name] != 1:
            raise RuntimeError('MIT mode readback failed')
    disabled()
    return result


def prepare_mit():
    from .native_sdk import selected_sdk
    sdk = selected_sdk(Path(__file__).resolve().parents[1])
    if Path(os.environ.get('MOTORBRIDGE_LIB', '')).resolve() != Path(sdk['path']):
        raise RuntimeError('MIT preparation requires the verified inference SDK')
    from rebot_b601_teleop import config as C
    from rebot_b601_teleop.feedback_acquisition import NativeFeedbackReader
    from rebot_b601_teleop.interface.rebot_b601_dm_interface import RebotB601DMInterface
    port = str(Path(C.DEFAULT_ARM_PORT).resolve())
    for proc in Path('/proc').glob('[0-9]*'):
        if int(proc.name) == os.getpid():continue
        try:
            for fd in (proc/'fd').iterdir():
                try:target = str(fd.resolve())
                except OSError:continue
                if target == port:raise RuntimeError('Serial owned by PID '+proc.name)
        except (FileNotFoundError, PermissionError, ProcessLookupError):pass
    reader = NativeFeedbackReader(timeout_s=.008, total_timeout_s=.012, maximum_skew_s=.004,
        expected_library_hash=sdk['sha256'])
    device = RebotB601DMInterface(port=C.DEFAULT_ARM_PORT, control_mode='mit', feedback_reader=reader)
    from .feedback_timing import protect_feedback_call
    from .feedback_runtime import InferenceFeedbackReader
    from .startup_feedback import StartupFeedbackReader
    protect_feedback_call(reader)
    gate = StartupFeedbackReader(InferenceFeedbackReader(reader),
                                 is_disabled=lambda: not device._enabled)
    device._feedback_reader = gate
    try:
        device._arm.connect();device._connected = True
        return restore_disabled_mit(device)
    finally:
        try:
            gate.write_diagnostics(Path(__file__).resolve().parents[1]/'var'/
                f'startup_feedback_prepare_{os.getpid()}_{time.monotonic_ns()}.jsonl', phase='mit_prepare')
        finally:
            _close_preparation_handles(device)


def _close_preparation_handles(device):
    # Normal close/disconnect submits disable commands: this helper only
    # closes handles, leaving enable/disable to the original controller.
    for ctrl in device._arm._ctrl_map.values():ctrl.close_bus()
    for motor in device._arm._motor_map.values():motor.close()
    for ctrl in device._arm._ctrl_map.values():ctrl.close()
    device._arm._ctrl_map.clear();device._arm._motor_map.clear()
    device._arm._connected = False;device._connected = False
