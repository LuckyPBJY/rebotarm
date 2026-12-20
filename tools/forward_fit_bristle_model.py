#!/usr/bin/env python3
"""Fit only the first recorded MIT trajectory, then validate unseen captures.

The forward plant evolves its own position/velocity/friction states. Recorded
native states supply observation bins and one declared initial equilibrium;
they never reset or force the evolving model. No hardware or profile edits.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import differential_evolution, least_squares

from fit_bristle_friction_model import solver, decode
from fit_timed_friction_model import load, POSITION_CODE, VELOCITY_CODE
from audit_native_actuator_response import wire_value


def trajectory(lib, capture, parameters, step=.0005, include_load=False):
    if hasattr(lib, 'drive_constrained_trajectory'):
        return lib.drive_constrained_trajectory(capture, parameters, include_load=include_load)
    if hasattr(lib, 'adaptive_friction_rollout'):
        from adaptive_friction_integration import adaptive_trajectory
        return adaptive_trajectory(lib, capture, parameters, include_load=include_load)
    scale, bias, fc, excess, width, stiffness, viscous = decode(parameters[:7])
    delay = float(parameters[7])
    force = float(capture['tau'][0, 2] - capture['nonlinear'][0, 2] - bias)
    q, v = np.empty(len(capture['t'])), np.empty(len(capture['t']))
    if len(parameters) == 11:
        load_q = np.empty(len(q))
        lib.elastic_bristle_rollout(len(q), np.ascontiguousarray(capture['t']), len(capture['command_t']),
            np.ascontiguousarray(capture['command_t'] + delay),
            np.ascontiguousarray(capture['command'].reshape(-1)),
            float(capture['mass'][0, 2, 2] * scale), float(capture['q'][0, 2] + POSITION_CODE / 2.),
            float(capture['v'][0, 2] + VELOCITY_CODE / 2.), float(capture['q'][0, 2]),
            *capture['gravity_coefficients'], bias, fc, excess, width, stiffness, viscous,
            float(capture['tau'][0, 2]), step, float(parameters[8]), float(np.exp(parameters[9])),
            float(np.exp(parameters[10])), q, v, load_q)
        return (q, v, load_q) if include_load else (q, v)
    lib.bristle_rollout(len(q), np.ascontiguousarray(capture['t']), len(capture['command_t']),
        np.ascontiguousarray(capture['command_t'] + delay),
        np.ascontiguousarray(capture['command'].reshape(-1)),
        float(capture['mass'][0, 2, 2] * scale), float(capture['q'][0, 2] + POSITION_CODE / 2.),
        float(capture['v'][0, 2] + VELOCITY_CODE / 2.), float(capture['q'][0, 2]),
        *capture['gravity_coefficients'], bias, fc, excess, width, stiffness, viscous, force, step, q, v)
    return q, v


def first_speed_event(t, v, threshold=.2):
    indices = np.flatnonzero(abs(v) > threshold)
    if not len(indices): return None
    i = int(indices[0])
    return dict(row=i, time_s=float(t[i]), direction=int(np.sign(v[i])), speed_rad_s=float(v[i]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--captures', type=Path, nargs='+', required=True)
    parser.add_argument('--seed-review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--generations', type=int, default=35)
    parser.add_argument('--fault-window', action='store_true',
                        help='Explicitly fit the training fault window and reject premature model overspeed')
    parser.add_argument('--elastic-mode', action='store_true',
                        help='Unqualified two-inertia/transmission-state hypothesis')
    parser.add_argument('--adaptive-integration', action='store_true',
                        help='Use the independently Radau-qualified adaptive numerical solver')
    parser.add_argument('--post-stop-s', type=float, default=0.)
    parser.add_argument('--drive-parameter-query', type=Path,
                        help='Constrain separate added rotor inertia using an actual disabled-only driver snapshot')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if args.drive_parameter_query and not (args.elastic_mode and args.adaptive_integration):
        parser.error('--drive-parameter-query requires --elastic-mode and --adaptive-integration')
    if args.adaptive_integration:
        from adaptive_friction_integration import adaptive_solver
        lib, cpp_sha = adaptive_solver(args.output / 'solver')
    else:
        lib, cpp_sha = solver(args.output / 'solver', elastic=args.elastic_mode)
    if args.drive_parameter_query:
        from drive_constrained_elastic import DriveConstrainedElasticPlant
        lib = DriveConstrainedElasticPlant(lib, args.drive_parameter_query)
    captures = [load(path, post_stop_s=args.post_stop_s) for path in args.captures]; train = captures[0]
    original_q, original_v = train['q'][:, 2], train['v'][:, 2]
    velocity_weight = np.sqrt(len(original_v) / max(np.count_nonzero(abs(original_v) > .015), .1 * len(original_v)))
    actual_event = first_speed_event(train['t'], original_v)
    if args.fault_window and actual_event is None:
        raise ValueError('Fault-focused fitting requires an original training speed-stop event')
    tail = ((train['t'] >= actual_event['time_s'] - .5) & (train['t'] <= actual_event['time_s'] + .5)
            if actual_event else np.zeros(len(original_v), bool))
    # Comparison is to the unchanged original quantization intervals. These
    # diagnostics are model residuals, never rewritten observations.
    def residual(parameters):
        q, v = trajectory(lib, train, parameters)
        q_error = q - np.clip(q, original_q, original_q + POSITION_CODE)
        v_error = v - np.clip(v, original_v, original_v + VELOCITY_CODE)
        global_residual = np.r_[q_error / np.radians(.25), v_error / .03 * velocity_weight]
        if not args.fault_window:
            return global_residual
        command_indices = np.searchsorted(train['command_t'] + parameters[7], train['t'], side='right') - 1
        u = train['command'][command_indices]
        predicted_torque = u[:, 2] * (u[:, 0] - q) + u[:, 3] * (u[:, 1] - v) + u[:, 4]
        torque_error = predicted_torque - np.clip(predicted_torque, train['tau'][:, 2], train['tau'][:, 2] + 56. / 4095.)
        tail_weight = np.sqrt(len(original_v) / np.count_nonzero(tail))
        before_fault = train['t'] < actual_event['time_s'] - .1
        premature = max(0., float(np.max(abs(v[before_fault]))) - .2)
        return np.r_[global_residual, torque_error / .15,
            tail_weight * q_error[tail] / np.radians(.25),
            tail_weight * v_error[tail] / .03,
            tail_weight * torque_error[tail] / .15,
            premature / .02 * np.sqrt(len(original_v))]
    evaluations = 0; integration_failures = 0
    def objective(parameters):
        nonlocal evaluations, integration_failures
        evaluations += 1
        try:
            values = residual(parameters)
        except ValueError:
            integration_failures += 1
            return 1e30
        return float(np.mean(values ** 2)) if np.isfinite(values).all() else 1e30
    selected_inverse = np.array(json.loads(args.seed_review.read_text())['selected']['coefficients'])
    initial = np.r_[np.log(selected_inverse[0]), selected_inverse[1], np.log(selected_inverse[2:6]), selected_inverse[6], 0.]
    bounds = [(np.log(.1), np.log(3.)), (-3., 3.), (np.log(.1), np.log(4.)),
        (np.log(.01), np.log(5.)), (np.log(.002), np.log(.15)),
        (np.log(10.), np.log(50000.)), (0., 20.), (-.002, .015)]
    if args.elastic_mode:
        if args.drive_parameter_query:
            initial = np.r_[initial, np.log(1000.), np.log(.2)]
            bounds += [(np.log(50.), np.log(10000.)), (np.log(.001), np.log(10.))]
        else:
            initial = np.r_[initial, .1, np.log(1000.), np.log(.2)]
            bounds += [(.01, .5), (np.log(50.), np.log(10000.)), (np.log(.001), np.log(10.))]
    def decoded(parameters):
        if args.drive_parameter_query:
            return lib.decoded(parameters)
        values = [*decode(parameters[:7]).tolist(), float(parameters[7])]
        if args.elastic_mode:
            values += [float(parameters[8]), float(np.exp(parameters[9])), float(np.exp(parameters[10]))]
        return values
    generation = 0; begin = time.monotonic()
    def checkpoint(parameters, convergence):
        nonlocal generation
        generation += 1
        if generation % 5 == 0 or generation == 1:
            record = dict(phase='training_first_capture_only', generation=generation,
                evaluations=evaluations, training_cost=objective(parameters), elapsed_s=time.monotonic() - begin,
                parameters=decoded(parameters),
                hardware_commands_issued=False)
            (args.output / 'progress.json').write_text(json.dumps(record, indent=2) + '\n')
            print(json.dumps(record), flush=True)
        return False
    result = differential_evolution(objective, bounds, x0=initial, seed=1709,
        popsize=6, maxiter=args.generations, tol=1e-4, polish=False, callback=checkpoint, workers=1)
    local = least_squares(residual, result.x, bounds=np.array(bounds).T,
        diff_step=1e-3, max_nfev=50, ftol=1e-8, xtol=1e-8, gtol=1e-8)
    parameters = local.x if objective(local.x) < result.fun else result.x
    final_cost = objective(parameters); cases, arrays = [], {}
    for index, capture in enumerate(captures):
        states = trajectory(lib, capture, parameters, include_load=args.elastic_mode)
        latent_q, latent_v = states[:2]
        q, v = wire_value(latent_q, -12.5, 12.5, 16), wire_value(latent_v, -10., 10., 12)
        original_q, original_v = capture['q'][:, 2], capture['v'][:, 2]
        moving = (abs(v) > .015) | (abs(original_v) > .015)
        q95 = float(np.percentile(abs(np.degrees(q - original_q)), 95))
        vrms = float(np.sqrt(np.mean((v[moving] - original_v[moving]) ** 2)))
        peak = float(max(abs(v))); actual_peak = float(max(abs(original_v)))
        actual_event = first_speed_event(capture['t'], original_v)
        predicted_event = first_speed_event(capture['t'], v)
        event_match = bool(actual_event and predicted_event
            and actual_event['direction'] == predicted_event['direction']
            and abs(actual_event['time_s'] - predicted_event['time_s']) <= .1)
        case = dict(capture=capture['folder'], held_out=index > 0, original_prefix_sha256=capture['source_sha256'],
            position_error_deg_p95=q95, moving_velocity_rms_rad_s=vrms,
            actual_peak_speed_rad_s=actual_peak, predicted_peak_speed_rad_s=peak,
            actual_first_speed_event=actual_event, predicted_first_speed_event=predicted_event,
            fault_direction_and_time_matched=event_match,
            state_reproduction_passed=q95 <= .75 and vrms <= .03 and abs(peak / actual_peak - 1.) <= .2,
            accurate_fault_reproduction_passed=q95 <= .75 and vrms <= .03 and abs(peak / actual_peak - 1.) <= .2 and event_match)
        cases.append(case); print(json.dumps(case), flush=True)
        if args.drive_parameter_query:
            case['constrained_inertias'] = lib.moments(capture, parameters)
        arrays.update({f'case{index}_' + name: value for name, value in dict(t=capture['t'],
            original_q3=original_q, original_v3=original_v, predicted_q3=q, predicted_v3=v,
            latent_q3=latent_q, latent_v3=latent_v).items()})
        if args.elastic_mode:
            arrays[f'case{index}_unobserved_load_q3'] = states[2]
            case['maximum_model_transmission_deflection_deg'] = float(max(abs(np.degrees(latent_q - states[2]))))
    report = dict(hardware_commands_issued=False, observations_modified=False, measured_states_forcing_rollout=False,
        physical_solution_validated=False, hardware_trial_allowed=False, controller_fix_validated=False,
        training_capture=train['folder'], training_cost=final_cost,
        fault_window_fit=args.fault_window,
        adaptive_integration=args.adaptive_integration, included_original_post_stop_s=args.post_stop_s,
        objective_definition=('Global q/v/torque residual plus equalized fault window[-0.5s,+0.5s] and premature-overspeed penalty'
                              if args.fault_window else 'Global q/v observation-bin residual'),
        elastic_mode=args.elastic_mode, parameters=decoded(parameters),
        parameter_order=['inertia_scale', 'load_and_torque_bias_nm', 'kinetic_nm', 'static_excess_nm',
            'velocity_width_rad_s', 'bristle_stiffness_nm_rad', 'viscous_nm_s_rad', 'host_alignment_offset_s',
            *(['motor_inertia_fraction', 'transmission_stiffness_nm_rad', 'transmission_damping_nm_s_rad'] if args.elastic_mode else [])],
        first_speed_event_tolerance_s=.1, state_tolerances=dict(position_error_deg_p95=.75,
            moving_velocity_rms_rad_s=.03, relative_peak_speed_error=.2),
        all_accurate_fault_reproduction_passed=all(c['accurate_fault_reproduction_passed'] for c in cases),
        cases=cases, global_fit_success=bool(result.success), local_fit_success=bool(local.success),
        objective_evaluations=evaluations, elapsed_s=time.monotonic() - begin,
        numerically_failed_objective_evaluations=integration_failures,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), solver_source_sha256=cpp_sha,
        limitations=['Single-axis conditional plant; physical mass/material and all-axis coupling remain unqualified.',
            'An elastic mode, if selected, is an unobserved hypothesis; actual encoder placement and load motion have not been independently verified.',
            'One global host alignment offset combines command/sample timing uncertainty; it is not physical delay identification.',
            'Initial equilibrium is inferred once; model states evolve independently afterward.',
            'Observations are retained exactly; observation-bin residuals do not interpolate or rewrite data.',
            'Even accurate plant replay would still require closed-loop controller and repair validation before hardware.'])
    if args.drive_parameter_query:
        from drive_constrained_elastic import PARAMETER_ORDER
        report['parameter_order'] = PARAMETER_ORDER
        report['drive_parameter_constraint'] = lib.describe()
        report['limitations'][1] = ('The static readback supports motor-coordinate observation compatibility; '
            'loaded output motion, absolute zero conventions and transmission parameters remain unobserved.')
        report['limitations'].append('The fixed reflected rotor inertia uses a drive estimate and an ideal rigid-gear assumption, not an independent mechanical measurement.')
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'rollout_arrays.npz', **arrays)
    (args.output / 'progress.json').write_text(json.dumps(dict(phase='complete_offline_assessment',
        accurate_reproduction_passed=report['all_accurate_fault_reproduction_passed'], elapsed_s=report['elapsed_s']), indent=2) + '\n')


if __name__ == '__main__':
    main()
