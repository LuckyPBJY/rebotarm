#!/usr/bin/env python3
"""Conditional equilibrium bounds from original two-encoder quiet blocks.

In a two-contact model, tau = motor_friction + K*(qm-ql). Across a genuinely
static block, motor friction can vary by at most2*Fs. If the two positions
remain in narrow bands, transmission torque variation is bounded by K times
their combined range. This exposes the stiffness/friction tradeoff; it does
not calibrate real torque, encoder error, or high-frequency hidden motion.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np


def minimum_motor_static_capacity(torque_span, motor_position_span, output_position_span,
                                  stiffness, output_gain=1., motor_error=0., output_error=0., torque_error=0.):
    if (min(torque_span, motor_position_span, output_position_span, stiffness,
            motor_error, output_error, torque_error) < 0 or output_gain <= 0
            or not np.all(np.isfinite([torque_span, motor_position_span, output_position_span,
                                      stiffness, output_gain, motor_error, output_error, torque_error]))):
        raise ValueError('Nonnegative finite ranges and positive observation gain required')
    force_span = max(0., torque_span - 2 * torque_error)
    relative_position_span = motor_position_span + 2 * motor_error + (output_position_span + 2 * output_error) / output_gain
    return max(0., force_span - stiffness * relative_position_span) / 2


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', type=Path, required=True)
    ap.add_argument('--models', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError('Use a fresh review directory')
    rows = [r for r in read(args.capture / 'output_positions.csv') if not r['error']]
    pm = [r for r in rows if r['rid'] == '80']; xo = [r for r in rows if r['rid'] == '81']
    runs = []; current = []; low = high = 0.
    for row in pm:
        value = float(row['value']); eligible = abs(float(row['nearest_native_v'])) < .0075
        continuous = bool(current and row['phase'] == current[-1]['phase']
                          and int(row['host_start_ns']) - int(current[-1]['host_end_ns']) < 80_000_000
                          and max(high, value) - min(low, value) < np.radians(.01))
        if not eligible or (current and not continuous):
            if len(current) >= 8:
                runs.append(current)
            current = []
        if eligible:
            if not current:
                low = high = value
            current.append(row); low = min(low, value); high = max(high, value)
    if len(current) >= 8:
        runs.append(current)
    blocks = []
    for run in runs:
        begin = int(run[0]['host_end_ns']); end = int(run[-1]['host_start_ns'])
        xrows = [r for r in xo if r['phase'] == run[0]['phase']
                 and begin < int(r['host_start_ns']) and int(r['host_end_ns']) < end]
        if len(xrows) < 8:
            continue
        q = np.array([float(r['value']) for r in run]); x = np.array([float(r['value']) for r in xrows])
        tau = np.array([float(r['nearest_native_tau']) for r in xrows])
        block = dict(phase=run[0]['phase'], original_pm_query_ids=[int(r['query_id']) for r in run],
                     original_xout_query_ids=[int(r['query_id']) for r in xrows],
                     first_leg_label=int(run[0]['leg']), last_leg_label=int(run[-1]['leg']),
                     duration_s=(end - begin) * 1e-9, mean_pm_deg=float(np.degrees(q.mean())),
                     original_pm_span_rad=float(np.ptp(q)), original_xout_span_rad=float(np.ptp(x)),
                     original_nearest_native_torque_span_nm=float(np.ptp(tau)),
                     eligible_for_equilibrium_screen=bool(run[0]['phase'] == 'sampling'
                                                          and (end - begin) >= 500_000_000 and np.ptp(tau) >= .4))
        blocks.append(block)
    selected = [b for b in blocks if b['eligible_for_equilibrium_screen']]
    if not selected:
        raise ValueError('No eligible original sampling quiet blocks')

    def bound(block, stiffness, gain, output_error_deg, torque_error):
        # The full torque code is already included as an uncertainty budget.
        return minimum_motor_static_capacity(block['original_nearest_native_torque_span_nm'],
                                             block['original_pm_span_rad'], block['original_xout_span_rad'],
                                             stiffness, gain, np.radians(.001), np.radians(output_error_deg),
                                             torque_error + 28 / 4095 + 1e-6)

    model_screens = []
    for path in args.models:
        model = json.loads(path.read_text()); p = dict(zip(model['parameter_order'], model['parameters']))
        gain = 1 + model['sensor_operator_fitted_to_training_only']['gain_delta']
        fs = p['motor_kinetic_nm'] + p['motor_static_excess_nm']
        screens = []
        for output_error in (0., .01, .025):
            for torque_error in (0., .1, .25):
                minima = [bound(b, p['transmission_stiffness_nm_rad'], gain, output_error, torque_error) for b in selected]
                screens.append(dict(assumed_output_position_error_each_read_deg=output_error,
                                    assumed_reported_to_actual_torque_error_each_nm=torque_error,
                                    largest_conditional_minimum_motor_static_capacity_nm=float(max(minima)),
                                    original_blocks_incompatible_with_strict_equilibrium_model=int(sum(v > fs for v in minima))))
        model_screens.append(dict(review=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                  stiffness_nm_rad=p['transmission_stiffness_nm_rad'], fitted_motor_static_capacity_nm=fs,
                                  fitted_output_observation_gain=gain, screens=screens,
                                  not_a_new_whole_capture_qualification=True))
    stiffness_grid = np.geomspace(50, 20000, 200)
    curves = {}
    for error in (0., .01, .025):
        curves[str(error)] = np.array([max(bound(b, k, 1., error, .1) for b in selected) for k in stiffness_grid])
    report = dict(schema='static_transmission_friction_identifiability_v1', capture=str(args.capture.resolve()),
                  hardware_commands_issued=False, original_states_modified=False, states_interpolated=False,
                  original_blocks=blocks, selected_sampling_blocks=len(selected), existing_model_screens=model_screens,
                  necessary_equilibrium_condition='2*Fs_motor >= torque_span_lower - K*(qm_span_upper + qload_span_upper)',
                  motor_position_error_each_read_assumption_deg=.001,
                  bounds_are_not_independent_sensor_or_torque_calibration=True,
                  stiffness_and_motor_friction_uniquely_identified=False,
                  physical_cause_identified=False, accurate_fault_reproduction_complete=False,
                  repair_validated=False, hardware_trial_allowed=False,
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  input_sha256=hashlib.sha256((args.capture / 'output_positions.csv').read_bytes()).hexdigest(),
                  limitations=['Genuine equilibrium is a tested interpretation of bounded position/velocity observations, not independently measured rest.',
                               'Sequential registers retain distinct original epochs; their observed spans do not certify hidden between-sample dynamics.',
                               'The inequality is conditional on affine output observation gain, real torque interpretation and no extra external force.',
                               'Calibration noise, rotor/load micro-oscillation and delayed physical acquisition can relax the apparent static constraint.',
                               'A feasible stiffness/friction pair is not a forward model, a unique cause or an accepted repair.'])
    args.output.mkdir(parents=True)
    source = Path(__file__); shutil.copyfile(source, args.output / source.name)
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'feasibility_curves.npz', stiffness=stiffness_grid, **{'error_' + k: v for k, v in curves.items()})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    for error, values in curves.items():
        ax.semilogx(stiffness_grid, values, label='Output error each read: %sdeg' % error)
    ax.set(xlabel='Assumed linear transmission stiffness (Nm/rad)',
           ylabel='Conditional minimum motor-side static capacity (Nm)',
           title='Conditional stiffness/friction tradeoff: gain1, torque error0.1Nm, motor error0.001deg')
    ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.savefig(args.output / 'conditional_feasibility.png', dpi=150); plt.close(fig)
    print(json.dumps(dict(selected_blocks=len(selected), existing_model_screens=model_screens), indent=2))


if __name__ == '__main__':
    main()
