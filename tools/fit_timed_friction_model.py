#!/usr/bin/env python3
"""Conditional J3 velocity-weakening model and held-out timed rollouts.

Fit force intervals on the FIRST capture only. Replay actual encoded MIT calls
against the model's own state at their recorded host completion epochs. Native
observations remain unchanged; latent initial states use declared code centres.
No hardware, controller/profile edit, or new-controller approval is performed.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import Bounds, LinearConstraint, minimize

from audit_native_actuator_response import wire_value

POSITION_CODE = 25. / 65535.
VELOCITY_CODE = 20. / 4095.


def load(folder, post_stop_s=0.):
    if not np.isfinite(post_stop_s) or post_stop_s < 0:
        raise ValueError('Nonnegative finite original post-stop interval required')
    control = []; terminal = None; cutoff = None
    with (folder / 'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row:
                continue
            if row['phase'] == 'sampling':
                if row['joint'] == '3':
                    control.append(row)
            elif control:
                if terminal is None:
                    terminal = row
                    cutoff = int(row['feedback_read_end_ns']) + round(post_stop_s * 1e9)
                elif int(row['feedback_read_end_ns']) > cutoff:
                    break
                if row['feedback_complete'] == '1' and row['observation_current'] == '1':
                    control.append(row)
                elif post_stop_s > 0:
                    raise ValueError('Unknown original post-stop feedback cannot be filled or inferred')
                if post_stop_s == 0:
                    break
    if not control or terminal is None:
        raise ValueError('An original terminated J3 probe is required')
    rows = control
    dense = folder / 'native_observations.csv'
    if dense.exists():
        first, last = (int(control[i]['feedback_read_end_ns']) for i in (0, -1))
        rows = []
        with dense.open() as stream:
            for row in csv.DictReader(stream):
                if None in row:
                    continue
                epoch = int(row['feedback_read_end_ns'])
                if epoch < first:
                    continue
                if epoch > last:
                    break
                rows.append(row)
    if any(row['feedback_complete'] != '1' for row in rows):
        raise ValueError('No inferred or incomplete native state may enter this model')
    ns = np.array([row['feedback_decoded_time_lower_ns3'] for row in rows], np.int64)
    if np.any(np.diff(ns) <= 0):
        raise ValueError('Non-advancing original decoder epochs')
    def field(name):
        return np.array([[float(row[f'feedback_raw_{name}{j}']) for j in range(1, 7)] for row in rows])
    q, v, tau = map(field, ('position', 'velocity', 'torque'))
    manifest = json.loads((folder / 'manifest.json').read_text())
    plan = json.loads(Path(manifest['source_plan']).read_text())
    urdf = Path(plan['urdf_path'])
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != plan['urdf_sha256']:
        raise ValueError('Original nominal URDF changed')
    model = pin.buildModelFromUrdf(str(urdf)); data = model.createData()
    mass, nonlinear = [], []
    for qq, vv in zip(q, v):
        pose, velocity = np.r_[qq, 0., 0.], np.r_[vv, 0., 0.]
        mm = pin.crba(model, data, pose).copy()[:6, :6]
        mass.append(.5 * (mm + mm.T)); nonlinear.append(pin.nonLinearEffects(model, data, pose, velocity).copy()[:6])
    mass, nonlinear = np.array(mass), np.array(nonlinear)
    calls = []
    with (folder / 'sdk_submissions.csv').open() as stream:
        for call in csv.DictReader(stream):
            if int(call['host_call_start_ns']) > int(rows[-1]['feedback_read_end_ns']):
                break
            if call['group'] == 'arm' and call['joint'] == '3':
                if (call['sdk_returned_success'], call['arguments_known'], call['host_call_time_known']) != ('1', '1', '1'):
                    raise ValueError('Unknown or failed SDK command history')
                if call['motor_model'] != '4340P':
                    raise ValueError('Unreviewed motor encoding')
                calls.append(call)
    ends = np.array([call['host_call_end_ns'] for call in calls], np.int64)
    command = np.column_stack([wire_value([float(call[name]) for call in calls], low, high, bits)
        for name, low, high, bits in (('position', -12.5, 12.5, 16), ('velocity', -10., 10., 12),
            ('kp', 0., 500., 12), ('kd', 0., 5., 12), ('torque', -28., 28., 12))])
    if not len(ends) or ends[0] > ns[0] or np.any(np.diff(ends) <= 0):
        raise ValueError('Missing ordered command provenance')
    q0 = np.r_[q[0], 0., 0.]
    def gravity(angle):
        pose = q0.copy(); pose[2] += angle
        return float(pin.computeGeneralizedGravity(model, data, pose)[2])
    gcos = gravity(0.); gsin = (gravity(.1) - gravity(-.1)) / (2 * math.sin(.1))
    return dict(folder=str(folder.resolve()), ns=ns, t=(ns - ns[0]) * 1e-9, q=q, v=v, tau=tau,
        mass=mass, nonlinear=nonlinear, command=command, command_t=(ends - ns[0]) * 1e-9,
        gravity_coefficients=[gcos, gsin], stop_reason=terminal['reason'],
        original_first_stop_s=(int(terminal['feedback_decoded_time_lower_ns3']) - ns[0]) * 1e-9,
        included_post_stop_s=post_stop_s,
        source_sha256=hashlib.sha256(json.dumps(dict(rows=rows, calls=calls), sort_keys=True).encode()).hexdigest())


def force_intervals(capture, width, duration=.08, asymmetric=False):
    t, q = capture['t'], capture['q']; v = capture['v'].copy()
    # Explicit latent code-centre estimate for model features only. The raw
    # original v remains in capture and is used unchanged for validation.
    v[:, :3] += VELOCITY_CODE / 2.
    x, y = [], []
    for begin in range(len(t)):
        end = int(np.searchsorted(t, t[begin] + duration))
        if end >= len(t):
            break
        displacement = q[end, 2] - q[begin, 2]; direction = np.sign(displacement)
        vv = v[begin:end + 1, 2]
        if abs(displacement) < 4 * POSITION_CODE or np.mean(direction * vv > .007) < .75:
            continue
        if np.any(direction * vv < -.007) or np.max(abs(v[begin:end + 1, [0, 1, 3, 4, 5]])) > .04:
            continue
        h = np.diff(t[begin:end + 1]); elapsed = t[end] - t[begin]
        if np.max(h) > .04:
            continue
        def mean(values):
            return float(np.sum(.5 * (values[:-1] + values[1:]) * h) / elapsed)
        mm = .5 * (capture['mass'][begin] + capture['mass'][end])
        momentum_force = float(mm[2] @ (v[end] - v[begin]) / elapsed)
        weakening = direction * mean(np.exp(-(vv / width) ** 2))
        x.append([momentum_force, 1., direction,
                  *([weakening if direction > 0 else 0., weakening if direction < 0 else 0.]
                    if asymmetric else [weakening]), mean(vv)])
        y.append(mean(capture['tau'][begin:end + 1, 2] - capture['nonlinear'][begin:end + 1, 2]))
    if len(x) < 6:
        raise ValueError('Insufficient qualified moving intervals')
    return np.array(x), np.array(y)


def stationary_range(capture):
    indices = []
    for end, epoch in enumerate(capture['t']):
        begin = np.searchsorted(capture['t'], epoch - .1)
        if end - begin < 3:
            continue
        if (np.max(abs(capture['v'][begin:end + 1, 2])) <= .0075
                and np.ptp(capture['q'][begin:end + 1, 2]) <= 2 * POSITION_CODE
                and np.max(abs(capture['v'][begin:end + 1, [0, 1, 3, 4, 5]])) < .03):
            indices.append(end)
    values = capture['tau'][indices, 2] - capture['nonlinear'][indices, 2]
    if len(values) < 10:
        raise ValueError('Insufficient stationary force evidence')
    return [float(values.min()), float(values.max())]


def rollout(capture, coefficients, width, substep=.001):
    scale, bias, fc = coefficients[:3]
    viscous = coefficients[-1]; mass = capture['mass'][0, 2, 2] * scale
    position = float(capture['q'][0, 2] + POSITION_CODE / 2.)
    velocity = float(capture['v'][0, 2] + VELOCITY_CODE / 2.)
    origin = float(capture['q'][0, 2]); gcos, gsin = capture['gravity_coefficients']
    time = 0.; command_index = np.searchsorted(capture['command_t'], 0., side='right') - 1
    positions, velocities = [position], [velocity]
    for epoch in capture['t'][1:]:
        while time < epoch - 1e-12:
            while command_index + 1 < len(capture['command_t']) and capture['command_t'][command_index + 1] <= time + 1e-12:
                command_index += 1
            next_call = capture['command_t'][command_index + 1] if command_index + 1 < len(capture['command_t']) else math.inf
            h = min(substep, epoch - time, next_call - time)
            if h <= 1e-12:
                time = min(epoch, next_call); continue
            p, vr, kp, kd, ff = capture['command'][command_index]
            angle = position - origin
            gravity = gcos * math.cos(angle) + gsin * math.sin(angle) + bias
            rhs = mass * velocity + h * (kp * (p - position) + kd * vr + ff - gravity)
            direction = velocity if abs(velocity) > 1e-12 else rhs
            excess = coefficients[3 if len(coefficients) == 5 or direction >= 0 else 4]
            dry = fc + excess * math.exp(-(velocity / width) ** 2)
            velocity = math.copysign(max(abs(rhs) - h * dry, 0.), rhs) / (mass + h * (kd + viscous))
            position += h * velocity; time += h
        positions.append(position); velocities.append(velocity)
    positions, velocities = np.array(positions), np.array(velocities)
    return wire_value(positions, -12.5, 12.5, 16), wire_value(velocities, -10., 10., 12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--asymmetric-static', action='store_true')
    args = parser.parse_args(); captures = [load(path) for path in args.captures]
    low_static, high_static = stationary_range(captures[0])
    constraint_rows = ([[0., 1., 1., 1., 0., 0.], [0., -1., 1., 0., 1., 0.]]
                       if args.asymmetric_static else [[0., 1., 1., 1., 0.], [0., -1., 1., 1., 0.]])
    constraints = LinearConstraint(constraint_rows,
                                  [high_static, -low_static], [np.inf, np.inf])
    bounds = Bounds([.01, -3., 0., *([0., 0.] if args.asymmetric_static else [0.]), 0.],
                    [5., 3., 5., *([5., 5.] if args.asymmetric_static else [5.]), 30.])
    grid = []
    for width in (.005, .01, .02, .04, .08, .16, .32):
        x, y = force_intervals(captures[0], width, asymmetric=args.asymmetric_static)
        result = minimize(lambda b: float(np.mean((x @ b - y) ** 2)),
            [1., -.3, 1.5, *([max(1., high_static, -low_static)] * (2 if args.asymmetric_static else 1)), 0.],
            jac=lambda b: 2 * x.T @ (x @ b - y) / len(y),
            bounds=bounds, constraints=constraints, method='SLSQP', options=dict(maxiter=300, ftol=1e-11))
        grid.append(dict(width_rad_s=width, coefficients=result.x.tolist(), success=bool(result.success),
                         training_force_rms_nm=float(np.sqrt(result.fun)), training_intervals=len(y)))
    selected = min((entry for entry in grid if entry['success']), key=lambda e: e['training_force_rms_nm'])
    coefficients = np.array(selected['coefficients']); width = selected['width_rad_s']; cases = []; frozen = {}
    for index, capture in enumerate(captures):
        pq, pv = rollout(capture, coefficients, width)
        moving = (abs(capture['v'][:, 2]) > .015) | (abs(pv) > .015)
        pos95 = float(np.percentile(abs(np.degrees(pq - capture['q'][:, 2])), 95))
        velocity_rms = float(np.sqrt(np.mean((pv[moving] - capture['v'][moving, 2]) ** 2)))
        actual_peak = float(max(abs(capture['v'][:, 2]))); predicted_peak = float(max(abs(pv)))
        peak_error = abs(predicted_peak / actual_peak - 1.)
        missed = capture['stop_reason'] == 'measured_speed' and predicted_peak < .2
        passed = pos95 <= .75 and velocity_rms <= .03 and peak_error <= .2 and not missed
        case = dict(capture=capture['folder'], held_out=index > 0, native_rows=len(pv),
            position_error_deg_p95=pos95, moving_velocity_rms_rad_s=velocity_rms,
            actual_peak_speed_rad_s=actual_peak, predicted_peak_speed_rad_s=predicted_peak,
            relative_peak_speed_error=peak_error, missed_actual_speed_stop=missed,
            strict_reproduction_passed=passed, original_prefix_sha256=capture['source_sha256'])
        try:
            xx, yy = force_intervals(capture, width, asymmetric=args.asymmetric_static)
            case['force_residual_nm_p50_p95'] = np.percentile(abs(xx @ coefficients - yy), [50, 95]).tolist()
        except ValueError as error:
            case['force_interval_qualification_error'] = str(error)
        cases.append(case)
        frozen.update({f'case{index}_' + name: value for name, value in dict(t=capture['t'],
            original_q3=capture['q'][:, 2], original_v3=capture['v'][:, 2], predicted_q3=pq, predicted_v3=pv,
            command_t=capture['command_t'], command=capture['command']).items()})
        print(json.dumps(case), flush=True)
    report = dict(hardware_commands_issued=False, native_states_modified=False, new_controller_approved=False,
        physical_solution_validated=False, training_capture=captures[0]['folder'],
        asymmetric_static=args.asymmetric_static,
        parameter_order=['nominal_inertia_scale', 'load_and_torque_bias_nm', 'kinetic_nm',
            *(['positive_static_excess_nm', 'negative_static_excess_nm'] if args.asymmetric_static else ['static_excess_nm']),
            'viscous_nm_s_rad'],
        stationary_force_range_relative_nominal_nm=[low_static, high_static], selected=selected, training_grid=grid,
        cases=cases, all_strict_reproduction_passed=all(c['strict_reproduction_passed'] for c in cases),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['Other five axes are mathematically held; drive compliance and independent output torque are unmeasured.',
            ('A local friction law with direction-dependent static excess and constant scaled inertia is a hypothesis.'
             if args.asymmetric_static else 'A single local symmetric velocity-weakening friction law and constant scaled inertia are hypotheses.'),
            'Host SDK completion and decoder epochs are not physical actuation or motor sample timestamps.',
            'Latent initial states use fixed native code centres; original native observations are unchanged.',
            'The model is selected by first-capture force residual only; later cases are held out.',
            'Passing force fits or local rollouts cannot certify the whole operating envelope or a new controller.'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'rollout_arrays.npz', **frozen)
    print(json.dumps(selected), flush=True)


if __name__ == '__main__':
    main()
