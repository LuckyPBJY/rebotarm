#!/usr/bin/env python3
"""Screen an omitted bristle-rate force term without adding a new controller.

Inverse features use original interval displacement. This is not independent
physical trajectory reproduction, and no observed state is interpolated.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from fit_timed_friction_model import load
from fit_bristle_friction_model import intervals, solver, friction_path


def force_path(capture, coefficients):
    _, bias, fc, excess, width, stiffness, _ = coefficients
    initial = capture['tau'][0, 2] - capture['nonlinear'][0, 2] - bias
    states = [initial]; cumulative = [0.]
    for dq, dt in zip(np.diff(capture['q'][:, 2]), np.diff(capture['t'])):
        if abs(dq) < 1e-30:
            final = average = states[-1]
        else:
            limit = fc + excess * np.exp(-(dq / dt / width) ** 2)
            target = np.copysign(limit, dq); distance = stiffness * abs(dq) / limit
            mean_decay = 1. - distance / 2 if distance < 1e-8 else -np.expm1(-distance) / distance
            final = target + (states[-1] - target) * np.exp(-distance)
            average = target + (states[-1] - target) * mean_decay
        states.append(final); cumulative.append(cumulative[-1] + average * dt)
    return np.array(states), np.array(cumulative)


def features(capture, coefficients, rotor):
    windows, momentum, target = intervals(capture)
    keep = []; last_end = -1
    for i, (begin, end, _) in enumerate(windows):
        if begin >= last_end:
            keep.append(i); last_end = end
    windows, momentum, target = windows[keep], momentum[keep], target[keep]
    state, cumulative = force_path(capture, coefficients)
    start, end = windows[:, 0].astype(int), windows[:, 1].astype(int); duration = windows[:, 2]
    mean_force = (cumulative[end] - cumulative[start]) / duration
    rate_force = (state[end] - state[start]) / duration
    vv = capture['v'][:, 2]
    integral_v = np.r_[0., np.cumsum(.5 * (vv[1:] + vv[:-1]) * np.diff(capture['t']))]
    mean_v = (integral_v[end] - integral_v[start]) / duration
    # Sufficient passivity bound for this hypothesis: B >= gamma*sigma0*(Fs/Fc-1).
    # With E=F^2/(2*sigma0), friction work minus E_dot is nonnegative for
    # |F|<=Fs when this inequality holds. This is not a plant certificate.
    fc, excess, stiffness = coefficients[2], coefficients[3], coefficients[5]
    passive_viscosity = stiffness * excess / fc
    response = target - mean_force - rotor * (vv[end] - vv[start]) / duration
    design = np.c_[momentum, np.ones(len(momentum)), mean_v, rate_force + passive_viscosity * mean_v]
    return design, response, windows, passive_viscosity, state, cumulative


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--query', type=Path, required=True)
    ap.add_argument('--shape-review', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args(); captures = [load(p) for p in a.captures]
    shape = np.array(json.loads(a.shape_review.read_text())['selected']['coefficients'])
    query = json.loads(a.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:
        raise ValueError('Complete driver parameter snapshot required')
    values = {r['name']: r['value'] for r in query['values'] if r['joint'] == 3 and not r['error']}
    rotor = values['Inertia'] * values['Gr'] ** 2
    datasets = [features(c, shape, rotor) for c in captures]
    x, y, _, passive, _, _ = datasets[0]
    fits = []
    for rate in (False, True):
        columns = 4 if rate else 3; xx = x[:, :columns]
        scale = np.maximum(np.linalg.norm(xx, axis=0), 1e-12)
        low = np.array([.1, -3., 0., 0.])[:columns]
        high = np.array([3., 3., 20., min(.05, 20. / passive)])[:columns]
        fit = lsq_linear(xx / scale, y, bounds=(low * scale, high * scale), tol=1e-12)
        fits.append(dict(parameters=fit.x / scale, success=bool(fit.success),
            condition_number=float(np.linalg.cond(xx / scale))))
    numerical, cases = [], []; lib, _ = solver(a.output.parent / 'bristle_rate_check_solver')
    for capture, (xx, yy, windows, _, state, cumulative) in zip(captures, datasets):
        reference = friction_path(lib, capture, shape)
        difference = float(max(abs(reference - cumulative - shape[6] * (capture['q'][:, 2] - capture['q'][0, 2]))))
        numerical.append(dict(capture=capture['folder'], force_integral_agrees_with_existing_exact_solver=difference < 1e-9,
            maximum_cumulative_force_difference_nm_s=difference))
        errors = [float(np.sqrt(np.mean((yy - xx[:, :len(f['parameters'])] @ f['parameters']) ** 2))) for f in fits]
        cases.append(dict(capture=capture['folder'], intervals=len(yy), original_row_windows=windows.tolist(),
            baseline_force_rms_nm=errors[0], frozen_bristle_rate_force_rms_nm=errors[1],
            fractional_rms_improvement=1. - errors[1] / errors[0],
            minimum20percent_improvement=errors[1] <= .8 * errors[0],
            latent_force_stays_within_assumed_static_bound=bool(max(abs(state)) <= shape[2] + shape[3] + 1e-9),
            original_prefix_sha256=capture['source_sha256']))
    report = dict(hardware_commands_issued=False, native_observations_modified=False,
        force_feature_screen_only=True, actual_fault_reproduced=False,
        bristle_shape_fitted_to_first_capture_only=shape.tolist(),
        candidate_force_equation='F + gamma*dF/dt + B*v; B=beta+gamma*sigma0*(Fs/Fc-1), beta>=0',
        candidate_supported=all(c['minimum20percent_improvement'] for c in cases[1:]),
        shape_training_review=str(a.shape_review.resolve()), cases=cases, numerical_cross_checks=numerical,
        baseline_fit={**fits[0], 'parameters': fits[0]['parameters'].tolist()},
        candidate_fit={**fits[1], 'parameters': fits[1]['parameters'].tolist()},
        passivity_viscosity_coefficient=passive, cause_identified=False,
        controller_repair_validated=False, hardware_trial_allowed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['A frozen-shape inverse force regression is not an independently evolving physical trajectory.',
            'Derivative of latent force is integrated analytically between original endpoints; it is not a measured friction state.',
            'A failed screen does not exclude every microdamping parameterization.',
            'The passivity inequality applies to this hypothetical bounded friction state, not the real robot.',
            'Nominal link load, drive-estimated rotor inertia and reported torque remain conditional assumptions.'])
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(dict(candidate_supported=report['candidate_supported'], baseline_parameters=fits[0]['parameters'].tolist(),
        candidate_parameters=fits[1]['parameters'].tolist(), cases=[{k:v for k,v in c.items() if k not in ('original_row_windows','original_prefix_sha256')} for c in cases]), indent=2))


if __name__ == '__main__':
    main()
