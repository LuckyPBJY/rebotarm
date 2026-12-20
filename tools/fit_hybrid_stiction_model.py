#!/usr/bin/env python3
"""Test a distinct static/kinetic friction hypothesis using original inputs.

Fit first capture only. All trajectories evolve their own q/v without measured
state forcing. Fitting this hypothesis does not establish a physical cause.
"""
import argparse
import ctypes
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize

from fit_timed_friction_model import load, POSITION_CODE, VELOCITY_CODE
from audit_native_actuator_response import wire_value
from forward_fit_bristle_model import first_speed_event


def solver(folder):
    source = Path(__file__).with_name('offline_hybrid_stiction_solver.cpp')
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    folder.mkdir(parents=True, exist_ok=True); libpath = folder / (sha + '.so')
    if not libpath.exists():
        subprocess.run(['g++', '-std=c++17', '-O3', '-shared', '-fPIC', str(source), '-o', str(libpath)], check=True)
    lib = ctypes.CDLL(str(libpath)); ptr = ctypes.POINTER(ctypes.c_double)
    lib.hybrid_stiction_rollout.argtypes = [ctypes.c_int, ptr, ctypes.c_int, ptr, ptr, ptr, ctypes.c_double, ptr]
    lib.hybrid_stiction_rollout.restype = ctypes.c_int
    return lib, sha


def trajectory(lib, capture, parameters, step=.0002):
    scale, bias, fc, ep, en, viscous, delay = parameters
    tt = np.ascontiguousarray(capture['t']); ct = np.ascontiguousarray(capture['command_t'] + delay)
    command = np.ascontiguousarray(capture['command'])
    q0 = capture['q'][0, 2] + POSITION_CODE / 2
    v0 = capture['v'][0, 2] + VELOCITY_CODE / 2
    if abs(v0) < 2e-6:
        v0 = 0.  # Explicit zero representative of the native bin containing0.
    constants = np.ascontiguousarray([capture['mass'][0, 2, 2] * scale, q0, v0,
        capture['q'][0, 2], *capture['gravity_coefficients'], bias, fc, ep, en, viscous])
    states = np.empty((len(tt), 2)); ptr = ctypes.POINTER(ctypes.c_double)
    def address(a): return a.ctypes.data_as(ptr)
    code = lib.hybrid_stiction_rollout(len(tt), address(tt), len(ct), address(ct), address(command),
        address(constants), step, address(states))
    if code:
        raise ValueError('Offline hybrid solver failure: ' + str(code))
    return states.T


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--generations', type=int, default=90)
    a = ap.parse_args(); a.output.mkdir(parents=True, exist_ok=True)
    captures = [load(p, post_stop_s=2.) for p in a.captures]; lib, sha = solver(a.output / 'solver')
    training = captures[0]; evaluations = 0; started = time.monotonic()
    def objective(x):
        nonlocal evaluations
        evaluations += 1
        try:
            q, v = trajectory(lib, training, x)
        except ValueError:
            return 1e9
        qraw, vraw = training['q'][:, 2], training['v'][:, 2]
        qr = np.maximum(np.maximum(qraw - q, q - qraw - POSITION_CODE), 0.) / np.radians(.25)
        vr = np.maximum(np.maximum(vraw - v, v - vraw - VELOCITY_CODE), 0.) / .03
        moving = abs(vraw) > .015
        fault = abs(training['t'] - training['original_first_stop_s']) <= .5
        residual = qr ** 2 + .4 * vr ** 2
        return float(np.mean(residual) + np.mean(residual[moving]) + 2 * np.mean(residual[fault]))
    bounds = [(.1, 3.), (-2., 2.), (.2, 3.), (0., 4.), (0., 4.), (0., 20.), (-.015, .015)]
    result = differential_evolution(objective, bounds, maxiter=a.generations, popsize=8, seed=1709,
        x0=[.75, -.28, 1.54, 1.45, 1.45, 0., 0.], polish=False, updating='immediate')
    local = minimize(objective, result.x, bounds=bounds, method='Powell', options=dict(maxiter=50, ftol=1e-7))
    parameters = local.x if local.fun < result.fun else result.x
    cases = []; arrays = {}
    for i, capture in enumerate(captures):
        q, v = trajectory(lib, capture, parameters)
        fq, fv = trajectory(lib, capture, parameters, step=.0001)
        refined_q_deg = float(max(abs(np.degrees(fq - q)))); refined_v = float(max(abs(fv - v)))
        pq = wire_value(q, -12.5, 12.5, 16); pv = wire_value(v, -10., 10., 12)
        qraw, vraw, t = capture['q'][:, 2], capture['v'][:, 2], capture['t']
        actual, predicted = first_speed_event(t, vraw), first_speed_event(t, pv)
        matched = bool(actual and predicted and actual['direction'] == predicted['direction']
            and abs(actual['time_s'] - predicted['time_s']) <= .1)
        moving = (abs(vraw) > .015) | (abs(pv) > .015)
        q95 = float(np.percentile(abs(np.degrees(pq - qraw)), 95))
        vrms = float(np.sqrt(np.mean((pv[moving] - vraw[moving]) ** 2)))
        peakerror = abs(float(max(abs(pv))) / float(max(abs(vraw))) - 1)
        numeric = refined_q_deg < .05 and refined_v < .005
        cases.append(dict(capture=capture['folder'], held_out=i > 0,
            original_prefix_sha256=capture['source_sha256'], position_error_deg_p95=q95,
            moving_velocity_rms_rad_s=vrms, relative_peak_speed_error=peakerror,
            actual_first_speed_event=actual, predicted_first_speed_event=predicted,
            fault_direction_and_time_matched=matched,
            step_refinement_max_position_difference_deg=refined_q_deg,
            step_refinement_max_velocity_difference_rad_s=refined_v,
            numerical_refinement_passed=numeric,
            accurate_fault_reproduction_passed=bool(q95 <= .75 and vrms <= .03 and peakerror <= .2 and matched and numeric)))
        arrays.update({f'case{i}_' + k: x for k, x in dict(t=t, original_q3=qraw, original_v3=vraw,
            predicted_q3=pq, predicted_v3=pv).items()})
    report = dict(hardware_commands_issued=False, observations_modified=False, cause_identified=False,
        repair_validated=False, hardware_trial_allowed=False, state_resets_during_rollout=False,
        training_capture=training['folder'], parameters=parameters.tolist(),
        parameter_order=['inertia_scale', 'load_bias_nm', 'kinetic_coulomb_nm', 'positive_static_excess_nm',
            'negative_static_excess_nm', 'viscous_nm_s_rad', 'host_alignment_offset_s'],
        global_fit_success=bool(result.success), local_fit_success=bool(local.success),
        objective_evaluations=evaluations, elapsed_s=time.monotonic() - started, cases=cases,
        all_accurate_fault_reproduction_passed=all(c['accurate_fault_reproduction_passed'] for c in cases),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), solver_source_sha256=sha,
        limitations=['Static/kinetic switching is a hypothesis; physical compliance and torque calibration remain unknown.',
            'Initial velocity uses an explicit zero representative when the original code bin contains zero.',
            'Repeated model-development use of these captures is not statistically fresh validation.',
            'A failed bounded optimization does not disprove the model family.',
            'Recorded stop commands are prescribed; no closed-loop controller repair is validated.'])
    (a.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(a.output / 'rollout_arrays.npz', **arrays)
    for case in cases: print(json.dumps(case), flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != 'cases'}), flush=True)


if __name__ == '__main__':
    main()
