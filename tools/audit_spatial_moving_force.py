#!/usr/bin/env python3
"""Screen angle-periodic terms in original interval momentum balances.

An inverse, moving-only diagnostic, not an independent rollout or a static
breakaway model. Rotor/electrical-angle integer harmonics are hypotheses;
their presence would not identify a mechanical or electromagnetic origin.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.optimize import lsq_linear
from fit_timed_friction_model import load, POSITION_CODE, VELOCITY_CODE


def intervals(c, width, frequencies, rotor, capture_index, split):
    t = c['t']; q = c['q'][:, 2] + POSITION_CODE / 2
    v = c['v'][:, 2] + VELOCITY_CODE / 2
    x, y, groups, endpoints = [], [], [], []
    for i in range(len(t)):
        j = int(np.searchsorted(t, t[i] + width))
        if j >= len(t):
            break
        if capture_index == 4 and c['ns'][i] < split <= c['ns'][j]:
            continue
        direction = np.sign(q[j] - q[i]); vv = v[i:j + 1]; dt = t[j] - t[i]
        if (abs(q[j] - q[i]) < 3 * POSITION_CODE or np.mean(direction * vv > .007) < .75
                or min(direction * vv) < -.007 or max(np.diff(t[i:j + 1])) > .04):
            continue

        def mean(a):
            return np.trapezoid(a, t[i:j + 1], axis=0) / dt

        acceleration = (v[j] - v[i]) / dt
        nominal_inertial_force = .5 * (c['mass'][i, 2, 2] + c['mass'][j, 2, 2]) * acceleration
        angles = q[i:j + 1, None] * frequencies[None, :]
        x.append(np.r_[nominal_inertial_force, 1., direction, mean(vv), mean(np.cos(angles)), mean(np.sin(angles))])
        y.append(mean(c['tau'][i:j + 1, 2] - c['nonlinear'][i:j + 1, 2]) - rotor * acceleration)
        groups.append(0 if capture_index == 0 else (1 if capture_index < 4 else (0 if c['ns'][j] < split else 2)))
        endpoints.append([i, j])
    return dict(x=np.asarray(x), y=np.asarray(y), groups=np.asarray(groups), endpoints=endpoints)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs=5, required=True)
    ap.add_argument('--query', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError('Use a fresh review directory')
    query = json.loads(args.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:
        raise ValueError('Complete existing read-only parameter capture required')
    values = {r['name']: r['value'] for r in query['values'] if r['joint'] == 3 and not r['error']}
    frequencies = np.asarray([values['Gr']] + [values['Gr'] * values['NPP'] * k for k in (1, 2, 3, 6)])
    rotor = values['Inertia'] * values['Gr'] ** 2
    captures = [load(p, post_stop_s=2.) for p in args.captures]
    with (args.captures[-1] / 'raw.csv').open() as stream:
        split = next(int(r['feedback_decoded_time_lower_ns3']) for r in csv.DictReader(stream)
                     if r['phase'] == 'sampling' and r['leg'] == '4')
    cases = []; arrays = {}
    for width in (.04, .08):
        packs = [intervals(c, width, frequencies, rotor, i, split) for i, c in enumerate(captures)]
        x = np.vstack([p['x'] for p in packs]); y = np.concatenate([p['y'] for p in packs])
        group = np.concatenate([p['groups'] for p in packs]); train = group == 0
        count = len(frequencies)

        def fit(columns):
            design = x[:, columns]
            result = lsq_linear(design[train], y[train],
                                bounds=([.1, -3., 0., 0.] + [-2.] * (len(columns) - 4),
                                        [3., 3., 5., 20.] + [2.] * (len(columns) - 4)), tol=1e-12)
            error = y - design @ result.x
            rms = [float(np.sqrt(np.mean(error[group == g] ** 2))) for g in (0, 1, 2)]
            return dict(coefficients=result.x.tolist(), force_rms_nm_training_historical_validation_continuation=rms,
                        bounded_linear_solver_success=bool(result.success),
                        training_design_rank=int(np.linalg.matrix_rank(design[train])), columns=columns)

        baseline = fit(list(range(4))); screens = []
        for indices in [[k] for k in range(count)] + [list(range(count))]:
            result = fit(list(range(4)) + [4 + k for k in indices] + [4 + count + k for k in indices])
            ratios = np.asarray(result['force_rms_nm_training_historical_validation_continuation']) / np.asarray(
                baseline['force_rms_nm_training_historical_validation_continuation'])
            result.update(frequencies_rad_inverse=frequencies[indices].tolist(),
                          force_rms_over_baseline_training_historical_validation_continuation=ratios.tolist(),
                          twenty_percent_improvement_on_both_validation_groups=bool(np.all(ratios[1:] <= .8)))
            screens.append(result)
        cases.append(dict(minimum_original_window_s=width, baseline=baseline, screens=screens,
                          intervals_by_capture=[dict(capture=c['folder'], original_endpoint_row_indices=p['endpoints'],
                                                     total=len(p['y']), training=int(sum(p['groups'] == 0)))
                                                for c, p in zip(captures, packs)]))
        arrays.update({str(width) + '_' + key: value for key, value in dict(x=x, y=y, group=group).items()})
    source = Path(__file__)
    report = dict(schema='spatial_moving_force_screen_v1', hardware_commands_issued=False,
                  original_states_modified=False, states_interpolated=False,
                  features_use_declared_latent_code_centres=True,
                  frequencies_rad_inverse=frequencies.tolist(),
                  reflected_rotor_inertia_assumption_kg_m2=rotor,
                  training_captures=[dict(capture=captures[0]['folder'], partition='whole'),
                                     dict(capture=captures[-1]['folder'], partition='first_four_legs_only', exclusive_end_ns=split)],
                  base_feature_order=['nominal_link_inertial_force', 'one', 'motion_direction', 'mean_velocity'],
                  target='mean(reported_torque - nominal_NLE) - assumed_rotor_inertia * delta_v / duration',
                  candidates_fitted_on_training_only=True,
                  simple_spatial_moving_force_extension_supported=any(
                      all(c['screens'][i]['twenty_percent_improvement_on_both_validation_groups'] for c in cases)
                      for i in range(len(cases[0]['screens']))),
                  cases=cases, physical_cause_identified=False, accurate_fault_reproduction_complete=False,
                  repair_validated=False, hardware_trial_allowed=False,
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  existing_parameter_query_sha256=hashlib.sha256(args.query.read_bytes()).hexdigest(),
                  source_prefix_sha256={c['folder']: c['source_sha256'] for c in captures},
                  limitations=['The screen uses moving intervals only and cannot rule out angle-dependent static capacity.',
                               'Nominal gravity/inertia, rotor interpretation and reported-to-physical torque remain uncalibrated.',
                               'Interval quadrature uses original native samples; fast angle harmonics can alias or cancel.',
                               'The raw position code spans substantial phase at the highest tested spatial frequencies.',
                               'Overlapping diagnostic intervals are correlated; no statistical confidence or unique physical cause is claimed.',
                               'A failed additive harmonic screen does not disprove all spatial friction or hidden transmission states.',
                               'Neither an inverse regression nor arithmetic success qualifies whole-capture reproduction.'])
    args.output.mkdir(parents=True)
    shutil.copyfile(source, args.output / source.name)
    shutil.copyfile(source.with_name('fit_timed_friction_model.py'), args.output / 'fit_timed_friction_model.py')
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'features.npz', **arrays)
    print(json.dumps(dict(spatial_moving_force_extension_supported=report['simple_spatial_moving_force_extension_supported'],
                          cases=[dict(width=c['minimum_original_window_s'], baseline=c['baseline'],
                                      screens=c['screens']) for c in cases]), indent=2))


if __name__ == '__main__':
    main()
