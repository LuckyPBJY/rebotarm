#!/usr/bin/env python3
"""Opt-in read-only native-feedback cadence check, never enables motors.

Default is a dry-run. --query-disabled requires all returned motor statuses0.
Only bus creation, native state queries and read-only handle cleanup are used.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'xr_teleop/rebot_b601_teleop'
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]
from rebot_b601_teleop.feedback_record import FEEDBACK_SPEC, feedback_snapshot


def collect(device, stream, *, count=300, hz=100., clock=time.monotonic_ns, sleep=time.sleep):
    """Only read_state is invoked on the injected device; raw attempts retained."""
    if not isinstance(count, int) or count < 2 or not np.isfinite(hz) or not 0 < hz <= 100:
        raise ValueError('At least2 queries and a positive rate at most100Hz required')
    fields = ['index', 'host_query_start_ns', 'host_query_end_ns', 'query_error']
    fields += [f'temperature_{kind}{j}' for kind in ('mos', 'rotor') for j in range(1, 8)]
    fields += ['feedback_' + name + (str(j + 1) if shape else '')
               for name, (shape, _) in FEEDBACK_SPEC.items() for j in range(shape[0] if shape else 1)]
    writer = csv.writer(stream); writer.writerow(fields)
    step = round(1e9 / hz); deadline = clock()
    frames, query_durations, lateness = [], [], []
    complete, failures, advances = 0, 0, True
    previous = None
    enabled_observed = False
    for index in range(count):
        delay = (deadline - clock()) * 1e-9
        if delay > 0:
            sleep(delay)
        start = clock(); lateness.append(max(0, start - deadline)); frame = None; error = ''
        try:
            device.read_state(); frame = device.last_feedback_frame
        except Exception as failure:
            error = type(failure).__name__ + ':' + str(failure)
            frame = getattr(failure, 'frame', None)
        end = clock(); query_durations.append(end - start)
        valid = bool(frame is not None and frame.complete and frame.status == 0
                     and np.all(frame.valid) and np.all(frame.fresh))
        enabled_observed = bool(frame is not None and np.any((frame.valid != 0) & (frame.motor_status != 0)))
        if valid:
            if previous is not None:
                advances &= bool(frame.read_end_ns > previous.read_end_ns and np.all(frame.sequence > previous.sequence))
            previous = frame; frames.append(frame.read_end_ns); complete += 1
        else:
            failures += 1
        snapshot = feedback_snapshot(frame, fault=not valid)
        row = [index, start, end, error]
        row += [format(float(value), '.17g') for field in ('temperature_mos', 'temperature_rotor')
                for value in (getattr(frame, field) if frame is not None else np.full(7, np.nan))]
        row += [format(float(value), '.17g') if np.issubdtype(dtype, np.floating) else int(value)
                for name, (_, dtype) in FEEDBACK_SPEC.items() for value in np.asarray(snapshot[name]).reshape(-1)]
        writer.writerow(row)
        if enabled_observed:
            break
        # Never issue catch-up queries after a missed slot. Every row is a real
        # attempted acquisition, and original timestamps are never resampled.
        deadline += step
        if end >= deadline:
            deadline = end + step
    epochs = np.array(frames, np.int64)
    intervals = np.diff(epochs) * 1e-6
    rate = (len(epochs) - 1) * 1e9 / (epochs[-1] - epochs[0]) if len(epochs) > 1 else 0.
    passed = (complete == count and not failures and advances and not enabled_observed
              and rate >= hz * .95 and len(intervals) > 0
              and np.percentile(intervals, 95) <= 1000. / hz * 1.2
              and intervals.max() <= 1000. / hz * 2.)
    return dict(readonly_rate_test_passed=bool(passed), requested_samples=count, complete_samples=complete,
        failed_acquisitions=failures, all_sequences_advanced=bool(advances),
        nonzero_motor_status_observed=enabled_observed, achieved_decoder_group_rate_hz=float(rate),
        query_duration_ms_p50_p95_p99_max=(np.percentile(query_durations, [50, 95, 99, 100]) * 1e-6).tolist() if query_durations else [],
        decoder_group_interval_ms_p50_p95_p99_max=np.percentile(intervals, [50, 95, 99, 100]).tolist() if len(intervals) else [],
        host_start_lateness_ms_p95_max=(np.percentile(lateness, [95, 100]) * 1e-6).tolist(),
        enable_called=False, MIT_commands_sent=False, automatic_disable_called=False,
        live_control_plus_feedback_qualified=False, physical_solution_validated=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--trace-review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--query-disabled', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text()); review = json.loads(args.trace_review.read_text())
    if review.get('schema') != 'sdk_trace_source_review_v1':
        raise ValueError('Reviewed read-only SDK path required')
    if hashlib.sha256(args.plan.read_bytes()).hexdigest() != review['baseline_plan_sha256']:
        raise ValueError('Reviewed baseline plan changed')
    for name, expected in review['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError('Reviewed read-only SDK path changed: ' + name)
    for name, expected in plan['source_sha256'].items():
        if hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Reviewed native feedback source changed: ' + name)
    print(json.dumps(dict(query_disabled=args.query_disabled, enable_called=False,
                         nominal_hz=100, samples=300)), flush=True)
    if not args.query_disabled:
        return
    if args.output.exists():
        raise ValueError('Refuse to overwrite a read-only capture')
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
    args.output.mkdir(parents=True)
    device = None
    try:
        device = RebotB601DMInterface(port=C.DEFAULT_ARM_PORT, control_mode='mit', feedback_reader=reader)
        device._arm.connect(); device._connected = True
        # No device.connect()/device.close(): their cleanup paths disable.
        with (args.output / 'native_readonly.csv').open('x', newline='') as stream:
            report = collect(device, stream)
        report.update(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      baseline_plan_sha256=review['baseline_plan_sha256'])
        (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report), flush=True)
    finally:
        if device is not None:
            close_readonly(device)


if __name__ == '__main__':
    main()
