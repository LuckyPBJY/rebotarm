#!/usr/bin/env python3
"""Isolate a local fault response using original motor-reported torque inputs.

This is a diagnostic with one declared initialization near each fault, NOT a
whole-capture reproduction or causal qualification. Recorded torque is held
between its original host decoder epochs; no q/v observation is interpolated,
smoothed, replaced or fed back into the evolving model after initialization.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pinocchio as pin

from adaptive_friction_integration import adaptive_solver, adaptive_trajectory
from fit_hybrid_stiction_model import solver as hybrid_solver, trajectory as hybrid_trajectory
from fit_timed_friction_model import load
from forward_fit_bristle_model import first_speed_event
from validate_frozen_post_stop_models import encode_parameters


def local_capture(original, lead_s=1., tail_s=.5):
    t = original['t']; stop = original['original_first_stop_s']
    begin = max(0, int(np.searchsorted(t, stop - lead_s, side='right') - 1))
    end = int(np.searchsorted(t, stop + tail_s, side='right'))
    local = original.copy()
    for key in ('q', 'v', 'tau', 'mass', 'nonlinear', 'ns'):
        local[key] = original[key][begin:end].copy()
    local['t'] = (local['ns'] - local['ns'][0]) * 1e-9
    local['command_t'] = original['command_t'] - t[begin]
    local['command'] = original['command'].copy()
    local['original_first_stop_s'] = stop - t[begin]
    # Other axes are locked at this local window's first actual pose. Rotating
    # the whole-capture coefficients alone would retain the old wrist pose.
    manifest = json.loads((Path(original['folder']) / 'manifest.json').read_text())
    plan = json.loads(Path(manifest['source_plan']).read_text())
    model = pin.buildModelFromUrdf(plan['urdf_path']); data = model.createData()
    def gravity(angle):
        pose = np.r_[local['q'][0], 0., 0.]; pose[2] += angle
        return float(pin.computeGeneralizedGravity(model, data, pose)[2])
    local['gravity_coefficients'] = [gravity(0.),
        (gravity(.1) - gravity(-.1)) / (2 * np.sin(.1))]
    return local, begin, end


def torque_driven(local, original, begin, end, shift_s):
    result = local.copy()
    # Include the genuine earlier native torque record so positive timing
    # shifts never require an invented prehistory value.
    start = max(0, begin - 10)
    result['command_t'] = (original['ns'][start:end] - original['ns'][begin]) * 1e-9 + shift_s
    result['command'] = np.zeros((end - start, 5))
    result['command'][:, 4] = original['tau'][start:end, 2]
    return result


def assess(capture, q, v):
    t, original_q, original_v = capture['t'], capture['q'][:, 2], capture['v'][:, 2]
    before = t <= capture['original_first_stop_s'] + 1e-10
    moving = (abs(v) > .015) | (abs(original_v) > .015)
    result = {}
    for name, mask in (('before_original_stop', before), ('after_original_stop', ~before)):
        result[name] = dict(rows=int(sum(mask)),
            position_error_deg_p95=float(np.percentile(abs(np.degrees(q[mask] - original_q[mask])), 95)),
            moving_velocity_rms_rad_s=float(np.sqrt(np.mean((v[mask & moving] - original_v[mask & moving]) ** 2)))
                if np.any(mask & moving) else 0.,
            predicted_peak_speed_rad_s=float(max(abs(v[mask]))),
            original_peak_speed_rad_s=float(max(abs(original_v[mask]))))
    result['original_first_speed_event'] = first_speed_event(t, original_v)
    result['predicted_first_speed_event'] = first_speed_event(t, v)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--model-reviews', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    adaptive, adaptive_sha = adaptive_solver(args.output / 'solver')
    hybrid, hybrid_sha = hybrid_solver(args.output / 'solver')
    captures = [load(path, post_stop_s=2.) for path in args.captures]
    models = []; arrays = {}
    for m, review_path in enumerate(args.model_reviews):
        review = json.loads(review_path.read_text())
        is_hybrid = 'positive_static_excess_nm' in review['parameter_order']
        values = review.get('parameters')
        if values is None:
            values = [*review['selected']['coefficients'], 0.]
        parameters = np.array(values) if is_hybrid else encode_parameters(values)
        run = (lambda c, p: hybrid_trajectory(hybrid, c, p, step=.0001)) if is_hybrid else (
            lambda c, p: adaptive_trajectory(adaptive, c, p, rtol=1e-10))
        cases = []
        for i, original in enumerate(captures):
            local, begin, end = local_capture(original)
            original_keys = dict(t=local['t'], original_q3=local['q'][:, 2],
                original_v3=local['v'][:, 2], original_tau3=local['tau'][:, 2])
            arrays.update({f'case{i}_' + key: value for key, value in original_keys.items()})
            modes = []
            for mode, shift in [('recorded_sdk_law', None), ('reported_torque_minus10ms', -.01),
                                ('reported_torque_zero_shift', 0.), ('reported_torque_plus10ms', .01)]:
                p = parameters.copy()
                driven = local
                if shift is not None:
                    driven = torque_driven(local, original, begin, end, shift)
                    p[-1 if is_hybrid else 7] = 0.
                q, v = run(driven, p)
                modes.append(dict(input_mode=mode, **assess(local, q, v)))
                arrays.update({f'model{m}_case{i}_{mode}_q': q, f'model{m}_case{i}_{mode}_v': v})
            cases.append(dict(capture=original['folder'], original_prefix_sha256=original['source_sha256'],
                first_original_row=begin, last_original_row=end - 1,
                initialization_relative_to_first_stop_s=float(original['t'][begin] - original['original_first_stop_s']),
                initialization_uses_one_original_q_v_bin_and_assumed_friction_equilibrium=True,
                modes=modes))
        models.append(dict(model_review=str(review_path.resolve()),
            model_review_sha256=hashlib.sha256(review_path.read_bytes()).hexdigest(),
            parameters_refitted=False, cases=cases))
    report = dict(hardware_commands_issued=False, native_observations_modified=False,
        state_resets_after_local_initialization=False, parameters_refitted=False,
        local_diagnostic_only=True, whole_capture_reproduction=False,
        cause_identified=False, controller_repair_validated=False, hardware_trial_allowed=False,
        models=models, solver_source_sha256=dict(adaptive=adaptive_sha, hybrid=hybrid_sha),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['A local reinitialization cannot qualify whole-capture fault reproduction.',
            'Motor-reported torque is not independently calibrated mechanical output torque.',
            'Zero-order-held torque is an input approximation at original host decoder epochs, not physical torque/sample timestamp verification.',
            'Timing variants are sensitivity cases, not new observations or a fitted delay.',
            'Initial friction/elastic load equilibrium is assumed, not observed.',
            'Failed frozen parameters do not disprove the corresponding physical model family.'])
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'local_arrays.npz', **arrays)
    for model in models:
        print(Path(model['model_review']).parent.name)
        for case in model['cases']:
            print(Path(case['capture']).name, [(m['input_mode'],
                round(m['before_original_stop']['position_error_deg_p95'], 3),
                round(m['before_original_stop']['moving_velocity_rms_rad_s'], 3),
                round(m['before_original_stop']['predicted_peak_speed_rad_s'], 3)) for m in case['modes']])


if __name__ == '__main__':
    main()
