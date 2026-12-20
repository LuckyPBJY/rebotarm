#!/usr/bin/env python3
"""Read-only MIT/telemetry consistency audit, not a plant identification.

Pair original native snapshots with preceding successful SDK submissions.
SDK completion and decoder times are host events, not actuation/sample times.
No measured position, velocity or torque is interpolated or replaced.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def wire_value(values, lower, upper, bits):
    """Mirror the reviewed Rust f32 clip/truncate/decode arithmetic."""
    lower, upper = np.float32(lower), np.float32(upper)
    values = np.clip(np.asarray(values, np.float32), lower, upper)
    maximum = np.float32((1 << bits) - 1)
    codes = ((values - lower) * maximum / (upper - lower)).astype(np.uint32)
    return (codes.astype(np.float32) * (upper - lower) / maximum + lower).astype(float)


def load_capture(folder, joint):
    rows = []
    with (folder / 'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row:
                continue
            if row['phase'] == 'sampling':
                rows.append(row)
            elif rows:
                if row['feedback_complete'] == '1' and row['observation_current'] == '1':
                    rows.append(row)
                break
    if not rows or any(row['feedback_complete'] != '1' or row['sdk_fault'] != '0' for row in rows):
        raise ValueError(f'Healthy original sampling prefix required: {folder}')
    def field(prefix, dtype=float):
        return np.array([row[prefix + str(joint)] for row in rows], dtype=dtype)
    epochs = field('feedback_decoded_time_lower_ns', np.int64)
    if np.any(np.diff(epochs) <= 0):
        raise ValueError('Original native decoder epochs must advance')
    calls = []
    with (folder / 'sdk_submissions.csv').open() as stream:
        for call in csv.DictReader(stream):
            if int(call['host_call_start_ns']) > epochs[-1]:
                break
            if call['group'] != 'arm' or int(call['joint']) != joint:
                continue
            if (call['arguments_known'], call['host_call_time_known'], call['sdk_returned_success']) != ('1', '1', '1'):
                raise ValueError('Cannot infer motor command state across unknown/failed calls')
            calls.append(call)
    ends = np.array([call['host_call_end_ns'] for call in calls], np.int64)
    if not len(ends) or np.any(np.diff(ends) <= 0):
        raise ValueError('Ordered successful SDK calls required')
    if {call['motor_model'] for call in calls} != {'4340P'}:
        raise ValueError('Wire ranges in this audit are reviewed only for4340P')
    def command(name, low, high, bits):
        return wire_value([float(call[name]) for call in calls], low, high, bits)
    return dict(folder=str(folder.resolve()), epochs=epochs, ends=ends,
                q=field('feedback_raw_position'), v=field('feedback_raw_velocity'),
                tau=field('feedback_raw_torque'),
                p=command('position', -12.5, 12.5, 16),
                vr=command('velocity', -10., 10., 12),
                ff=command('torque', -28., 28., 12),
                kp=command('kp', 0., 500., 12), kd=command('kd', 0., 5., 12),
                prefix_sha256=hashlib.sha256(json.dumps(dict(rows=rows, calls=calls), sort_keys=True).encode()).hexdigest())


def samples(capture, lag_frames, command_delay_ms):
    # A lag is a diagnostic pairing hypothesis, never a rewrite of telemetry.
    source = np.arange(len(capture['epochs']) - lag_frames)
    observed = source + lag_frames
    command = np.searchsorted(capture['ends'], capture['epochs'][source] - int(command_delay_ms * 1e6), side='right') - 1
    if np.any(command < 0):
        raise ValueError('Missing earlier command provenance')
    error = capture['p'][command] - capture['q'][source]
    velocity_error = capture['vr'][command] - capture['v'][source]
    ff = capture['ff'][command]
    design = np.column_stack((error, velocity_error, ff, np.ones(len(source))))
    fixed = capture['kp'][command] * error + capture['kd'][command] * velocity_error + ff
    return design, capture['tau'][observed], fixed, abs(capture['v'][source]) > .015


def metrics(residual, moving):
    return dict(rows=len(residual), moving_rows=int(sum(moving)),
                residual_nm_p50_p95=np.percentile(abs(residual), [50, 95]).tolist(),
                residual_rms_nm=float(np.sqrt(np.mean(residual ** 2))),
                moving_residual_rms_nm=float(np.sqrt(np.mean(residual[moving] ** 2))) if moving.any() else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures', type=Path, nargs='+', required=True)
    parser.add_argument('--joint', type=int, default=3, choices=(1, 2, 3))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    captures = [load_capture(path, args.joint) for path in args.captures]
    grid = []
    for lag in range(4):
        for delay in (0, 2, 4, 6, 8, 10, 15, 20, 30, 40, 60):
            x, y, fixed, moving = samples(captures[0], lag, delay)
            coefficients, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
            grid.append(dict(torque_lag_frames=lag, command_delay_ms=delay,
                             fixed=metrics(y - fixed, moving),
                             fitted=metrics(y - x @ coefficients, moving),
                             fitted_coefficients=coefficients.tolist(), design_rank=int(rank),
                             design_condition_number=float(singular[0] / singular[-1])))
    # Select using the FIRST capture only. Later captures are held out from
    # delay selection and from fitted coefficient estimation.
    selected = min(grid, key=lambda entry: entry['fixed']['residual_rms_nm'])
    equivalent = [dict(torque_lag_frames=entry['torque_lag_frames'],
                       command_delay_ms=entry['command_delay_ms']) for entry in grid
                  if entry['fixed']['residual_rms_nm'] <= selected['fixed']['residual_rms_nm'] + .001]
    lag, delay = selected['torque_lag_frames'], selected['command_delay_ms']
    coefficients = np.array(selected['fitted_coefficients'])
    assessments = []
    for index, capture in enumerate(captures):
        entry = dict(capture=capture['folder'], held_out=index > 0,
                     original_prefix_sha256=capture['prefix_sha256'])
        x, y, fixed, moving = samples(capture, 0, 0)
        entry['nominal_zero_lag'] = metrics(y - fixed, moving)
        x, y, fixed, moving = samples(capture, lag, delay)
        entry['selected_host_pairing_fixed_gains'] = metrics(y - fixed, moving)
        entry['selected_host_pairing_fitted_gains'] = metrics(y - x @ coefficients, moving)
        assessments.append(entry)
    report = dict(hardware_commands_issued=False, measured_states_modified=False,
                  physical_gains_identified=False, physical_solution_validated=False,
                  joint=args.joint, coefficient_order=['kp', 'kd', 'ff_scale', 'offset_nm'],
                  timing_selection_capture=captures[0]['folder'], selected=selected,
                  fixed_law_pairings_within_0_001_nm_rms_of_best=equivalent,
                  exact_physical_delay_identified=False,
                  captures=assessments, training_grid=grid,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  limitations=[
                      'Successful SDK calls are not wire delivery or motor acknowledgements.',
                      'Decoder epochs bound host decode events, not physical acquisition times.',
                      'Quantization uses the reviewed4340P protocol; no motor parameter readback is asserted.',
                      'Fitted gains can absorb telemetry filtering, hidden drive state and timing error.',
                      'A fitted delay cannot distinguish drive response from torque telemetry filtering.',
                      'This is a force-consistency diagnostic, not a new closed-loop plant or controller approval.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'training_grid'}, indent=2))


if __name__ == '__main__':
    main()
