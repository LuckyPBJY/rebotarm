#!/usr/bin/env python3
"""Conditional necessary momentum bounds for a rigid, passive-friction axis.

Tests the combined interpretation of native velocity/torque, nominal inertia,
gravity and host epochs. Failure does NOT identify which assumption is wrong.
The conservative drive envelope is the maximum observed directed effort in
the interval, plus declared uncertainty, throughout the entire interval.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from fit_timed_friction_model import load, VELOCITY_CODE


def required_extra_drive(mass, directed_delta_v, duration, maximum_directed_effort,
                         velocity_code_width=VELOCITY_CODE, extra_epoch_error_each=0.):
    if (mass <= 0 or duration <= 0 or velocity_code_width < 0 or extra_epoch_error_each < 0
            or not np.all(np.isfinite([mass, directed_delta_v, duration, maximum_directed_effort,
                                      velocity_code_width, extra_epoch_error_each]))):
        raise ValueError('Finite physical bounds required')
    minimum_delta = max(0., directed_delta_v - velocity_code_width - 2e-6)
    return mass * minimum_delta / (duration + 2 * extra_epoch_error_each) - maximum_directed_effort


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', type=Path, required=True)
    ap.add_argument('--query', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError('Use a fresh review directory')
    c = load(args.capture, post_stop_s=2.)
    query = json.loads(args.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:
        raise ValueError('Complete existing read-only drive capture required')
    values = {r['name']: r['value'] for r in query['values'] if r['joint'] == 3 and not r['error']}
    rotor = values['Inertia'] * values['Gr'] ** 2
    mass = c['mass'][0, 2, 2] + rotor
    t = c['t']; v = c['v'][:, 2]; effort = c['tau'][:, 2] - c['nonlinear'][:, 2]
    cases = []; arrays = {}
    for minimum_width in (.009, .019, .039, .079, .159):
        selected = []
        for i in range(len(t)):
            j = int(np.searchsorted(t, t[i] + minimum_width))
            if j >= len(t):
                break
            direction = float(np.sign(v[i] + v[j])); delta = direction * (v[j] - v[i])
            if (min(direction * v[i:j + 1]) < .025 or delta - VELOCITY_CODE < .02
                    or max(np.diff(t[i:j + 1])) > .022):
                continue
            maximum = float(max(direction * effort[i:j + 1]) + 56 / 4095 + 2e-6)
            selected.append([i, j, t[i], t[j], direction, delta, maximum])
        data = np.asarray(selected)
        if not len(data):
            raise ValueError('No eligible moving acceleration windows')
        sensitivities = []
        for time_error in (0., .001, .002, .005):
            extra = np.array([required_extra_drive(mass, row[5], row[3] - row[2], row[6],
                                                   extra_epoch_error_each=time_error) for row in data])
            sensitivities.append(dict(assumed_extra_acquisition_epoch_error_each_s=time_error,
                                      intervals=len(data),
                                      intervals_requiring_extra_effort_over_budget={str(b): int(sum(extra > b))
                                                                                  for b in (0., .25, .5, 1., 2.)},
                                      maximum_extra_directed_effort_needed_nm=float(max(extra))))
        worst_indices = np.argsort([required_extra_drive(mass, row[5], row[3] - row[2], row[6])
                                    for row in data])[-5:][::-1]
        worst = [dict(original_begin_row=int(data[k, 0]), original_end_row=int(data[k, 1]),
                      begin_s=float(data[k, 2]), end_s=float(data[k, 3]), direction=int(data[k, 4]),
                      reported_directed_delta_velocity_rad_s=float(data[k, 5]),
                      maximum_reported_effort_minus_nominal_nle_including_torque_code_nm=float(data[k, 6]),
                      additional_directed_effort_needed_at_zero_extra_timing_error_nm=float(
                          required_extra_drive(mass, data[k, 5], data[k, 3] - data[k, 2], data[k, 6])))
                 for k in worst_indices]
        cases.append(dict(minimum_host_decoder_window_s=minimum_width, sensitivity=sensitivities, worst_intervals=worst))
        arrays[str(minimum_width)] = data
    source = Path(__file__)
    report = dict(schema='conditional_rigid_passive_momentum_observation_audit_v1',
                  hardware_commands_issued=False, original_states_modified=False, states_interpolated=False,
                  capture=c['folder'], source_prefix_sha256=c['source_sha256'],
                  nominal_link_inertia_kg_m2=float(c['mass'][0, 2, 2]),
                  assumed_reflected_rotor_inertia_kg_m2=rotor, assumed_rigid_combined_inertia_kg_m2=float(mass),
                  necessary_condition='M * directed_delta_v <= duration * maximum_directed_effort; passive friction cannot aid motion.',
                  cases=cases, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  existing_query_sha256=hashlib.sha256(args.query.read_bytes()).hexdigest(),
                  combined_nominal_instantaneous_rigid_interpretation_has_10ms_violations=bool(
                      cases[0]['sensitivity'][0]['intervals_requiring_extra_effort_over_budget']['0.0']),
                  physical_velocity_noise_identified=False, transmission_elasticity_identified=False,
                  motor_fault_identified=False, cause_identified=False,
                  accurate_fault_reproduction_complete=False, repair_validated=False, hardware_trial_allowed=False,
                  assumptions=['The native velocity bins bound instantaneous physical velocity at epochs near host decoding.',
                               'Motion keeps the observed sign throughout each interval.',
                               'Native reported torque bounds real applied effort and no larger hidden between-sample drive pulse occurs.',
                               'Nominal rigid link inertia and gravity are accurate within explicitly considered budgets.',
                               'Other-joint coupling, external forces and elastic energy do not provide extra unmodeled positive work.'],
                  limitations=['A violation rejects this combined set of assumptions, not a particular physical component.',
                               'Host decoder epochs are not motor acquisition timestamps; the time budgets are sensitivity assumptions.',
                               'The actual torque and link/rotor inertia interpretations have not been independently calibrated.',
                               'Elastic motor/load relative motion can accelerate the rotor without the entire rigid link inertia.',
                               'Passing a necessary acceleration bound is not a sufficient physical model or repaired controller.'])
    args.output.mkdir(parents=True)
    shutil.copyfile(source, args.output / source.name)
    shutil.copyfile(source.with_name('fit_timed_friction_model.py'), args.output / 'fit_timed_friction_model.py')
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'original_intervals.npz', **arrays)
    print(json.dumps(dict(assumed_rigid_inertia=mass, cases=[{k: v for k, v in c.items() if k != 'worst_intervals'}
                                                          for c in cases]), indent=2))


if __name__ == '__main__':
    main()
