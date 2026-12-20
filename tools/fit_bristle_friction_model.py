#!/usr/bin/env python3
"""Offline bristle-state hypothesis, with independent timed MIT rollouts.

The internal friction force retains displacement history (Dahl/LuGre family,
bristle-rate damping fixed0). It is an unqualified hypothesis, not a repair.
Primary reference: https://lup.lub.lu.se/search/ws/files/6363840/8498924.pdf
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import least_squares

from fit_timed_friction_model import load, stationary_range, POSITION_CODE, VELOCITY_CODE
from audit_native_actuator_response import wire_value


def solver(directory, elastic=False):
    base = Path(__file__).with_name('offline_bristle_solver.cpp')
    source = base.with_name('offline_elastic_solver.cpp') if elastic else base
    digest = hashlib.sha256(source.read_bytes() + (base.read_bytes() if elastic else b'')).hexdigest()
    path = directory / ('bristle_' + digest[:12] + '.so')
    directory.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        subprocess.run(['g++', '-std=c++17', '-O3', '-shared', '-fPIC', str(source), '-o', str(path)], check=True)
    lib = ct.CDLL(str(path.resolve()))
    array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
    lib.bristle_intervals.argtypes = [ct.c_size_t, array, array, *([ct.c_double] * 6), array]
    lib.bristle_intervals.restype = None
    lib.bristle_rollout.argtypes = [ct.c_size_t, array, ct.c_size_t, array, array,
                                  *([ct.c_double] * 14), array, array]
    lib.bristle_rollout.restype = None
    if elastic:
        lib.elastic_bristle_rollout.argtypes = [ct.c_size_t, array, ct.c_size_t, array, array,
                                               *([ct.c_double] * 17), array, array, array]
        lib.elastic_bristle_rollout.restype = None
    return lib, digest


def intervals(capture):
    t, q, v = capture['t'], capture['q'], capture['v']
    windows, momentum, response = [], [], []; last_static = -1.
    for begin in range(len(t)):
        end = int(np.searchsorted(t, t[begin] + .08))
        if end >= len(t): break
        if np.max(abs(v[begin:end + 1, [0, 1, 3, 4, 5]])) > .04: continue
        dt = np.diff(t[begin:end + 1]); elapsed = t[end] - t[begin]
        if max(dt) > .04: continue
        displacement = q[end, 2] - q[begin, 2]; direction = np.sign(displacement)
        moving = (abs(displacement) >= 4 * POSITION_CODE
                  and np.mean(direction * v[begin:end + 1, 2] > .007) >= .75
                  and not np.any(direction * v[begin:end + 1, 2] < -.007))
        stationary = (np.max(abs(v[begin:end + 1, 2])) <= .0075
                      and np.ptp(q[begin:end + 1, 2]) <= POSITION_CODE
                      and t[begin] - last_static >= .25)
        if not moving and not stationary: continue
        if stationary: last_static = t[begin]
        mm = .5 * (capture['mass'][begin] + capture['mass'][end])
        momentum.append(float(mm[2] @ (v[end] - v[begin]) / elapsed))
        force = capture['tau'][begin:end + 1, 2] - capture['nonlinear'][begin:end + 1, 2]
        response.append(float(np.sum(.5 * (force[:-1] + force[1:]) * dt) / elapsed))
        windows.append((begin, end, elapsed))
    if len(windows) < 10: raise ValueError('Insufficient original force intervals')
    return np.array(windows), np.array(momentum), np.array(response)


def decode(values):
    return np.array([np.exp(values[0]), values[1], *np.exp(values[2:6]), values[6]])


def friction_path(lib, capture, coefficients):
    _, bias, fc, excess, width, stiffness, viscous = coefficients
    dq = np.ascontiguousarray(np.diff(capture['q'][:, 2]))
    dt = np.ascontiguousarray(np.diff(capture['t']))
    initial = float(capture['tau'][0, 2] - capture['nonlinear'][0, 2] - bias)
    average = np.empty(len(dq))
    lib.bristle_intervals(len(dq), dq, dt, fc, excess, width, stiffness, initial, viscous, average)
    return np.r_[0., np.cumsum(average * dt)]


def rollout(lib, capture, coefficients, step=.0005):
    scale, bias, fc, excess, width, stiffness, viscous = coefficients
    initial = float(capture['tau'][0, 2] - capture['nonlinear'][0, 2] - bias)
    position, velocity = np.empty(len(capture['t'])), np.empty(len(capture['t']))
    lib.bristle_rollout(len(position), np.ascontiguousarray(capture['t']), len(capture['command_t']),
        np.ascontiguousarray(capture['command_t']), np.ascontiguousarray(capture['command'].reshape(-1)),
        float(capture['mass'][0, 2, 2] * scale), float(capture['q'][0, 2] + POSITION_CODE / 2.),
        float(capture['v'][0, 2] + VELOCITY_CODE / 2.), float(capture['q'][0, 2]),
        *capture['gravity_coefficients'], bias, fc, excess, width, stiffness, viscous, initial, step,
        position, velocity)
    return wire_value(position, -12.5, 12.5, 16), wire_value(velocity, -10., 10., 12)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    lib, cpp_sha = solver(args.output / 'solver')
    captures = [load(path) for path in args.captures]; train = captures[0]
    windows, momentum, target = intervals(train)
    starts, stops = windows[:, 0].astype(int), windows[:, 1].astype(int); durations = windows[:, 2]
    low, high = stationary_range(train)
    def residual(x):
        coefficients = decode(x); scale, bias, fc, excess, *_ = coefficients
        cumulative = friction_path(lib, train, coefficients)
        mean = (cumulative[stops] - cumulative[starts]) / durations
        constraints = np.array([max(0., high - bias - fc - excess),
                                max(0., -low + bias - fc - excess)]) * np.sqrt(len(target))
        return np.r_[scale * momentum + bias + mean - target, constraints]
    lower = [np.log(.1), -3., np.log(.1), np.log(.01), np.log(.002), np.log(10.), 0.]
    upper = [np.log(3.), 3., np.log(4.), np.log(5.), np.log(.15), np.log(50000.), 20.]
    fits = []
    for stiffness in (300., 3000., 30000.):
        initial = [np.log(.76), -.24, np.log(1.5), np.log(1.5), np.log(.01), np.log(stiffness), 0.]
        result = least_squares(residual, initial, bounds=(lower, upper),
            loss='soft_l1', f_scale=.15, max_nfev=250, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        entry = dict(seed_stiffness=stiffness, coefficients=decode(result.x).tolist(),
                     robust_training_cost=float(result.cost), success=bool(result.success),
                     evaluations=result.nfev, training_force_rms_nm=float(np.sqrt(np.mean(residual(result.x)[:-2] ** 2))))
        fits.append(entry); print(json.dumps(entry), flush=True)
    selected = min(fits, key=lambda f: f['robust_training_cost']); coefficients = np.array(selected['coefficients'])
    cases, arrays = [], {}
    for index, capture in enumerate(captures):
        pq, pv = rollout(lib, capture, coefficients)
        moving = (abs(pv) > .015) | (abs(capture['v'][:, 2]) > .015)
        position95 = float(np.percentile(abs(np.degrees(pq - capture['q'][:, 2])), 95))
        velocity_rms = float(np.sqrt(np.mean((pv[moving] - capture['v'][moving, 2]) ** 2)))
        actual_peak = float(max(abs(capture['v'][:, 2]))); peak = float(max(abs(pv)))
        missed = capture['stop_reason'] == 'measured_speed' and peak < .2
        case = dict(capture=capture['folder'], held_out=index > 0,
            position_error_deg_p95=position95, moving_velocity_rms_rad_s=velocity_rms,
            actual_peak_speed_rad_s=actual_peak, predicted_peak_speed_rad_s=peak,
            missed_speed_stop=missed,
            strict_reproduction_passed=position95 <= .75 and velocity_rms <= .03 and abs(peak / actual_peak - 1) <= .2 and not missed,
            original_prefix_sha256=capture['source_sha256'])
        cases.append(case)
        arrays.update({f'case{index}_' + key: value for key, value in dict(t=capture['t'],
            original_q3=capture['q'][:, 2], original_v3=capture['v'][:, 2], predicted_q3=pq, predicted_v3=pv).items()})
        print(json.dumps(case), flush=True)
    report = dict(hardware_commands_issued=False, observations_modified=False,
        physical_solution_validated=False, new_controller_approved=False,
        model='J3 bristle-force state with velocity weakening and viscous friction; bristle-rate damping fixed0',
        reference='https://lup.lub.lu.se/search/ws/files/6363840/8498924.pdf',
        parameter_order=['inertia_scale', 'load_and_torque_bias_nm', 'kinetic_nm', 'static_excess_nm',
                         'velocity_width_rad_s', 'bristle_stiffness_nm_rad', 'viscous_nm_s_rad'],
        training_capture=train['folder'], training_intervals=len(target), fits=fits, selected=selected,
        cases=cases, all_strict_reproduction_passed=all(c['strict_reproduction_passed'] for c in cases),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), solver_source_sha256=cpp_sha,
        limitations=['Single-axis nominal URDF model; other-axis dynamic reaction and physical masses remain unqualified.',
            'Inverse fitting uses original interval displacement to drive a hypothetical internal friction state.',
            'Forward validation uses model-generated displacement, not measured-state forcing.',
            'Initial friction equilibrium is inferred from the original first torque and nominal dynamics.',
            'Host call/decode timing is not an identified physical transport or torque-loop delay.',
            'A successful numerical or local model test would not establish a full repaired controller.'])
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'rollout_arrays.npz', **arrays)


if __name__ == '__main__':
    main()
