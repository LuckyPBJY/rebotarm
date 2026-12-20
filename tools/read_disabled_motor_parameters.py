#!/usr/bin/env python3
"""Prepared opt-in parameter query; default is an offline source review only.

Never enables/disables, changes mode, writes registers or sends MIT commands.
The explicit --query-disabled option must only be used after user permission
for this read-only exception to the current offline-only investigation.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'xr_teleop/rebot_b601_teleop'
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]
from rebot_b601_teleop.feedback_record import feedback_snapshot

# Public manufacturer register identifiers. Reading an RW register uses the
# same read-only request as an RO register; no write/store API is reachable.
REGISTERS = (
    (1, 'KT_Value', 'f32'), (11, 'Damp', 'f32'), (12, 'Inertia', 'f32'),
    (14, 'sw_ver', 'u32'), (16, 'NPP', 'u32'), (17, 'Rs', 'f32'),
    (18, 'Ls', 'f32'), (19, 'Flux', 'f32'), (20, 'Gr', 'f32'),
    (21, 'PMAX', 'f32'), (22, 'VMAX', 'f32'), (23, 'TMAX', 'f32'),
    (24, 'I_BW', 'f32'), (30, 'GREF', 'f32'), (32, 'V_BW', 'f32'),
    (33, 'IQ_c1', 'f32'), (36, 'sub_ver', 'u32'),
    (80, 'p_m', 'f32'), (81, 'xout', 'f32'),
)


def json_frame(frame):
    result = {k: np.asarray(v).tolist() for k, v in feedback_snapshot(frame).items()}
    for name in ('temperature_mos', 'temperature_rotor'):
        result[name] = np.asarray(getattr(frame, name)).tolist()
    def represent(value):
        if isinstance(value, list):
            return [represent(item) for item in value]
        # An unavailable attempt is JSON null, never a manufactured value.
        return None if isinstance(value, float) and not math.isfinite(value) else value
    return {name: represent(value) for name, value in result.items()}


def collect(device, motors, emit, *, timeout_ms=100, clock=time.monotonic_ns):
    if len(motors) != 3 or not isinstance(timeout_ms, int) or not 1 <= timeout_ms <= 100:
        raise ValueError('Exactly three reviewed motors and a timeout at most100ms required')
    previous = None; count = 0; values = []; error = None
    def check_disabled():
        nonlocal previous
        device.read_state(); frame = device.last_feedback_frame
        emit(dict(kind='native_state', frame=json_frame(frame)))
        if (not frame.complete or frame.status != 0 or not np.all(frame.valid)
                or not np.all(frame.fresh) or np.any(frame.motor_status != 0)):
            raise RuntimeError('Complete fresh disabled states required; no motor-state change is attempted')
        if not np.isfinite(np.r_[frame.position, frame.velocity, frame.torque]).all():
            raise RuntimeError('Nonfinite native state')
        if np.any(abs(frame.velocity[:6]) > .03):
            raise RuntimeError('Arm movement observed; parameter reads aborted')
        if previous is not None and (frame.read_end_ns <= previous.read_end_ns
                or np.any(frame.sequence <= previous.sequence)):
            raise RuntimeError('Native state did not advance')
        previous = frame
    try:
        for joint, motor in enumerate(motors, 1):
            for rid, name, dtype in REGISTERS:
                check_disabled()
                start = clock(); value = None; failure = None; invalid_value = None
                try:
                    value = (motor.get_register_f32 if dtype == 'f32' else motor.get_register_u32)(rid, timeout_ms)
                    if not math.isfinite(value):
                        invalid_value = repr(value); value = None
                        raise ValueError('Nonfinite register response')
                except Exception as exc:
                    failure = type(exc).__name__ + ': ' + str(exc)
                record = dict(kind='register_read', joint=joint, rid=rid, name=name, dtype=dtype,
                    host_start_ns=start, host_end_ns=clock(), value=value, error=failure,
                    invalid_value_repr=invalid_value)
                emit(record); values.append(record); count += 1
                if failure:
                    raise RuntimeError('Register query failed; no retry/write/enable is attempted')
        check_disabled()
    except Exception as exc:
        error = type(exc).__name__ + ': ' + str(exc)
    return dict(readonly_parameter_query_complete=error is None and count == 3 * len(REGISTERS),
        register_queries_attempted=count, expected_queries=3 * len(REGISTERS), values=values,
        error=error, enable_called=False, disable_called=False, mode_written=False,
        registers_written=False, MIT_commands_sent=False, physical_cause_identified=False)


def review_sources(plan_path, trace_review_path):
    plan = json.loads(plan_path.read_text()); review = json.loads(trace_review_path.read_text())
    if review.get('schema') != 'sdk_trace_source_review_v1':
        raise ValueError('Reviewed native source path required')
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != review['baseline_plan_sha256']:
        raise ValueError('Baseline plan changed')
    evidence = {}
    for path, expected in review['source_sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
            raise ValueError('Reviewed source changed: ' + path)
        evidence[path] = expected
    for name, expected in plan['source_sha256'].items():
        path = PACKAGE / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Reviewed source changed: ' + str(path))
        evidence[str(path)] = expected
    for path in (Path(__file__), PACKAGE / 'scripts/run_joint_identification.py',
                 PACKAGE / 'scripts/collect_static_support.py'):
        evidence[str(path.resolve())] = hashlib.sha256(path.read_bytes()).hexdigest()
    return plan, evidence


def main():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--trace-review', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--query-disabled', action='store_true')
    args = ap.parse_args()
    plan, evidence = review_sources(args.plan, args.trace_review)
    if args.output.exists():
        raise ValueError('Refuse to overwrite an existing review/query')
    args.output.mkdir(parents=True)
    report = dict(query_requested=args.query_disabled, hardware_commands_issued=False,
        motor_ids=[1, 2, 3], registers=REGISTERS, register_queries=3 * len(REGISTERS),
        maximum_single_register_timeout_ms=100, enable_called=False, disable_called=False,
        mode_written=False, registers_written=False, MIT_commands_sent=False,
        user_permission_required_before_query=True, source_sha256=evidence,
        source_plan=str(args.plan.resolve()), source_trace_review=str(args.trace_review.resolve()),
        not_a_powered_motion_trial=True, powered_trial_allowed=False)
    (args.output / 'source_review.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    if not args.query_disabled:
        return
    feedback = plan['controller_live']['feedback_acquisition']
    os.environ['MOTORBRIDGE_LIB'] = feedback['library_path']
    from rebot_b601_teleop import config as C
    from collect_static_support import assert_exclusive
    from run_joint_identification import close_readonly
    from rebot_b601_teleop.feedback_acquisition import NativeFeedbackReader
    from rebot_b601_teleop.interface import RebotB601DMInterface
    reader = NativeFeedbackReader(timeout_s=feedback['timeout_s'], total_timeout_s=feedback['total_timeout_s'],
        maximum_skew_s=feedback['maximum_decoder_skew_s'], expected_library_hash=feedback['library_sha256'])
    assert_exclusive(C.DEFAULT_ARM_PORT)
    device = None
    try:
        device = RebotB601DMInterface(port=C.DEFAULT_ARM_PORT, control_mode='mit', feedback_reader=reader)
        device._arm.connect(); device._connected = True
        motors = [device._arm._motor_map[name] for name in C.ARM_JOINT_NAMES[:3]]
        with (args.output / 'native_query_events.jsonl').open('x') as stream:
            def emit(record):
                stream.write(json.dumps(record) + '\n'); stream.flush()
            result = collect(device, motors, emit)
        result['source_review_sha256'] = hashlib.sha256((args.output / 'source_review.json').read_bytes()).hexdigest()
        (args.output / 'query_result.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
    finally:
        if device is not None:
            close_readonly(device)


if __name__ == '__main__':
    main()
