#!/usr/bin/env python3
"""Refit conditional J3 dynamics from frozen actual commands, offline only.

Train on captures 1/2; do not use captures 3/4 for parameter selection. The
one-step fit resets only a *model* to each original observation, while the
separate full rollout never resets. Both metrics are disclosed. No observed
state is interpolated or replaced and no hardware module is imported.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares


PARAMETER_NAMES = ('inertia_scale', 'kinetic_nm', 'static_excess_nm',
    'weakening_width_rad_s', 'load_offset_nm', 'gravity_scale', 'viscous_nm_s_rad')
LOW = np.array([.2, .4, .02, .005, -2., .7, 0.])
HIGH = np.array([3., 4., 3., .15, 2., 1.3, 10.])
INITIAL = np.array([1., 1.8297979064, .7942016729, .06, -.4443586651, 1., 0.])


def load_cases(directory):
    report = json.loads((directory / 'validation.json').read_text())
    data = np.load(directory / 'validation_arrays.npz', allow_pickle=False)
    cases = []
    for result in report['results']:
        prefix = result['frozen_inputs_prefix'] + '_'
        case = {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}
        for name, expected in result['frozen_inputs_sha256'].items():
            if hashlib.sha256(case[name].tobytes()).hexdigest() != expected:
                raise ValueError('Frozen data hash mismatch')
        case['result'] = result
        cases.append(case)
    if len(cases) != 4:
        raise ValueError('Expected four explicitly reviewed J3 runs')
    return cases


def advance(parameters, case, q, v, indices, delay_s=0., substeps=24):
    """Vectorized independent intervals; scalar indices also support rollout."""
    scale, fc, excess, width, offset, gravity_scale, viscous = parameters
    mass, gcos, gsin = case['plant_parameters'][:3]
    mass *= scale
    indices = np.asarray(indices)
    previous = np.maximum(0, indices - 1)
    duration = case['t'][indices + 1] - case['t'][indices]
    h = duration / substeps
    q, v = np.array(q, dtype=float, copy=True), np.array(v, dtype=float, copy=True)
    for step in range(substeps):
        selected = np.where((step + .5) * h < delay_s, previous, indices)
        kp = case['kp'][selected]
        kd = np.minimum(case['kd'][selected], 5.)
        angle = q - case['q0'][2]
        gravity = gravity_scale * (gcos * np.cos(angle) + gsin * np.sin(angle)) + offset
        motor = kp * (case['command_q'][selected] - q) + kd * (case['command_v'][selected] - v) + case['ff'][selected]
        motor = np.clip(motor, -27., 27.)
        # Remove only the motor's explicit damping before the implicit solve.
        # Added plant viscosity belongs solely in the denominator.
        rhs = mass * v + h * (motor + kd * v - gravity)
        dry = fc + excess * np.exp(-(v / width) ** 2)
        v = np.sign(rhs) * np.maximum(0., abs(rhs) - h * dry) / (mass + h * (kd + viscous))
        q += h * v
    return q, v


def evaluate(parameters, case, delay_s):
    q, v = case['measured_q'], case['measured_v']
    _, step_v = advance(parameters, case, q[:-1], v[:-1], np.arange(len(q) - 1), delay_s)
    moving = (abs(v[1:]) > .015) | (abs(step_v) > .015)
    one_step_rms = float(np.sqrt(np.mean((step_v[moving] - v[1:][moving]) ** 2)))
    # Sequential rollout: no injection of recorded state after initial sample.
    pq, pv = np.empty_like(q), np.empty_like(v)
    pq[0], pv[0] = q[0], v[0]
    for i in range(len(q) - 1):
        pq[i+1], pv[i+1] = advance(parameters, case, pq[i], pv[i], i, delay_s)
    moving = (abs(v) > .015) | (abs(pv) > .015)
    pos95 = float(np.percentile(abs(np.degrees(pq - q)), 95))
    rms = float(np.sqrt(np.mean((pv[moving] - v[moving]) ** 2)))
    peak = float(abs(pv).max())
    actual_peak = float(abs(v).max())
    missed = case['result']['actual_speed_guard_stop'] and peak < .2
    passed = pos95 <= .75 and rms <= .03 and abs(peak/actual_peak - 1.) <= .20 and not missed
    metrics = dict(profile=case['result']['profile'], run=case['result']['run'],
        one_step_moving_velocity_rms_rad_s=one_step_rms,
        full_rollout_position_error_deg_p95=pos95,
        full_rollout_moving_velocity_rms_rad_s=rms,
        actual_peak_speed_rad_s=actual_peak, predicted_peak_speed_rad_s=peak,
        missed_actual_speed_guard=bool(missed), strict_reproduction_passed=bool(passed))
    return metrics, dict(predicted_q=pq, predicted_v=pv, one_step_predicted_v=step_v)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = load_cases(args.directory)
    train = cases[:2]
    def residual(parameters, delay):
        errors = []
        for case in train:
            q, v = case['measured_q'], case['measured_v']
            _, predicted = advance(parameters, case, q[:-1], v[:-1], np.arange(len(q)-1), delay)
            weights = np.where((abs(v[:-1]) > .015) | (abs(v[1:]) > .015), 1., .2)
            errors.append(weights * (predicted - v[1:]) / .03)
        return np.concatenate(errors)
    fits = []
    for delay in (0., .002, .005, .01):
        for inertia in (.4, 1.):
            x0 = INITIAL.copy(); x0[0] = inertia
            fit = least_squares(lambda p:residual(p, delay), x0,
                bounds=(LOW, HIGH), x_scale='jac', loss='soft_l1', f_scale=1., max_nfev=200)
            # Selection uses only the two training captures.
            cost = float(np.mean(residual(fit.x, delay) ** 2))
            result = dict(parameters=dict(zip(PARAMETER_NAMES, map(float, fit.x))),
                delay_s=delay, training_mean_square_scaled_velocity_error=cost,
                optimizer_success=bool(fit.success), nfev=int(fit.nfev))
            fits.append(result); print(json.dumps(result), flush=True)
    selected = min(fits, key=lambda x:x['training_mean_square_scaled_velocity_error'])
    parameters = np.array([selected['parameters'][name] for name in PARAMETER_NAMES])
    assessed, arrays = [], {}
    for index, case in enumerate(cases):
        metrics, prediction = evaluate(parameters, case, selected['delay_s'])
        metrics['partition'] = 'training' if index < 2 else 'held_out'
        assessed.append(metrics)
        prefix = case['result']['frozen_inputs_prefix']
        arrays.update({prefix+'_'+key:value for key,value in prediction.items()})
        print(json.dumps(metrics), flush=True)
    summary = dict(hardware_commands_issued=False, physical_parameters_changed=False,
        observed_states_modified=False, train_cases=['capture1','capture2'],
        held_out_cases=['capture3','capture4'], held_out_cases_used_for_selection=False,
        training_objective='one_step_native_velocity_error',
        selected=selected, training_fits=fits, results=assessed,
        held_out_strict_reproduction_passed=all(r['strict_reproduction_passed'] for r in assessed[2:]),
        damping_solution_validated_for_hardware=False,
        parameter_interpretation='Conditional effective fit, not uniquely identified physical inertia, load or friction.',
        limitations=['The full rollout is evaluated separately; one-step accuracy alone never passes the physical-reproduction gate.',
            'The four capture results have previously been inspected; held-out means excluded from this parameter fit, not a blinded physical trial.',
            'Five other axes are held mathematically fixed; unknown motor/current-loop dynamics are not separated.',
            'Delay candidates are model assumptions, not measured actuation delays.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__), args.directory/'validation.json', args.directory/'validation_arrays.npz')})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'velocity_fit.json').write_text(json.dumps(summary, indent=2)+'\n')
    np.savez_compressed(args.output/'velocity_fit_arrays.npz', **arrays)


if __name__ == '__main__':
    main()
