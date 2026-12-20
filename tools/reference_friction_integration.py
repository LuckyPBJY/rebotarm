#!/usr/bin/env python3
"""Independent error-controlled integration of the frozen physical hypotheses.

Integrate to every original observation/SDK boundary. No t_eval, dense-output
resampling or measured-state resets. Only independently evolved model states
are returned. Original q/v/torque and timestamps remain unchanged.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from fit_timed_friction_model import load, POSITION_CODE, VELOCITY_CODE
from audit_native_actuator_response import wire_value
from forward_fit_bristle_model import first_speed_event


def integrate(capture, coefficients, *, elastic=False, rtol=1e-8):
    scale, bias, fc, excess, width, stiffness, viscous, delay = coefficients[:8]
    mass = float(capture['mass'][0, 2, 2] * scale)
    position = float(capture['q'][0, 2] + POSITION_CODE / 2.)
    velocity = float(capture['v'][0, 2] + VELOCITY_CODE / 2.)
    origin = float(capture['q'][0, 2]); gcos, gsin = capture['gravity_coefficients']
    def gravity(q):
        return gcos * math.cos(q - origin) + gsin * math.sin(q - origin) + bias
    if elastic:
        fraction, spring, damper = coefficients[8:11]
        motor_mass, load_mass = mass * fraction, mass * (1 - fraction)
        load_position = position
        for _ in range(50):
            angle = load_position - origin
            derivative = -gcos * math.sin(angle) + gsin * math.cos(angle)
            increment = (spring * (position - load_position) - gravity(load_position)) / (spring + derivative)
            load_position += float(np.clip(increment, -.1, .1))
            if abs(increment) < 1e-12: break
        force = float(capture['tau'][0, 2] - spring * (position - load_position))
        state = np.array([position, velocity, load_position, velocity, force])
        absolute = np.array([1e-11, 1e-10, 1e-11, 1e-10, 1e-9]) * (rtol / 1e-8)
    else:
        force = float(capture['tau'][0, 2] - capture['nonlinear'][0, 2] - bias)
        state = np.array([position, velocity, force])
        absolute = np.array([1e-11, 1e-10, 1e-9]) * (rtol / 1e-8)
    command_times = capture['command_t'] + delay
    command_index = int(np.searchsorted(command_times, 0., side='right') - 1)
    if command_index < 0: raise ValueError('Missing original preceding SDK call')
    time = 0.; states = [state.copy()]; evaluations = 0; segments = 0
    for epoch in capture['t'][1:]:
        while time < epoch - 1e-12:
            while command_index + 1 < len(command_times) and command_times[command_index + 1] <= time + 1e-12:
                command_index += 1
            next_command = command_times[command_index + 1] if command_index + 1 < len(command_times) else math.inf
            end = min(float(epoch), float(next_command))
            if end <= time + 1e-12:
                time = end; continue
            p, vr, kp, kd, ff = capture['command'][command_index]
            if elastic:
                def rhs(_, y):
                    q, v, ql, vl, f = y
                    limit = fc + excess * math.exp(-(v / width) ** 2)
                    transfer = spring * (q - ql) + damper * (v - vl)
                    motor = kp * (p - q) + kd * (vr - v) + ff
                    return [v, (motor - transfer - f - viscous * v) / motor_mass,
                            vl, (transfer - gravity(ql)) / load_mass,
                            stiffness * v - stiffness * abs(v) * f / limit]
            else:
                def rhs(_, y):
                    q, v, f = y
                    limit = fc + excess * math.exp(-(v / width) ** 2)
                    motor = kp * (p - q) + kd * (vr - v) + ff
                    return [v, (motor - gravity(q) - f - viscous * v) / mass,
                            stiffness * v - stiffness * abs(v) * f / limit]
            result = solve_ivp(rhs, (time, end), state, method='Radau', rtol=rtol, atol=absolute)
            if not result.success or not np.isfinite(result.y[:, -1]).all():
                raise ValueError('Independent integration failed: ' + result.message)
            state = result.y[:, -1]; evaluations += result.nfev; segments += 1; time = end
        states.append(state.copy())
    return np.array(states), dict(rhs_evaluations=evaluations, original_event_segments=segments, method='Radau', rtol=rtol)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--model-reviews', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    captures = [load(path, post_stop_s=2.) for path in args.captures]
    results, frozen = [], {}
    for model_index, path in enumerate(args.model_reviews):
        model = json.loads(path.read_text()); parameters = model['parameters']; elastic = bool(model.get('elastic_mode', False))
        for index, capture in enumerate(captures):
            a, stats = integrate(capture, parameters, elastic=elastic, rtol=1e-7)
            b, strict_stats = integrate(capture, parameters, elastic=elastic, rtol=1e-9)
            delta_q, delta_v = max(abs(a[:, 0] - b[:, 0])), max(abs(a[:, 1] - b[:, 1]))
            native_q = wire_value(b[:, 0], -12.5, 12.5, 16); native_v = wire_value(b[:, 1], -10., 10., 12)
            actual_v = capture['v'][:, 2]; moving = (abs(native_v) > .015) | (abs(actual_v) > .015)
            record = dict(model_review=str(path.resolve()), capture=capture['folder'],
                integration_precision_converged=bool(delta_q < POSITION_CODE / 10 and delta_v < VELOCITY_CODE / 10),
                tolerance_refinement_max_q_difference_deg=float(np.degrees(delta_q)),
                tolerance_refinement_max_v_difference_rad_s=float(delta_v),
                position_error_deg_p95=float(np.percentile(abs(np.degrees(native_q - capture['q'][:, 2])), 95)),
                moving_velocity_rms_rad_s=float(np.sqrt(np.mean((native_v[moving] - actual_v[moving]) ** 2))),
                original_first_speed_event=first_speed_event(capture['t'], actual_v),
                reference_model_first_speed_event=first_speed_event(capture['t'], native_v),
                original_prefix_sha256=capture['source_sha256'], loose_stats=stats, strict_stats=strict_stats)
            results.append(record); print(json.dumps(record), flush=True)
            frozen.update({f'model{model_index}_case{index}_' + key: value for key, value in dict(t=capture['t'],
                original_q3=capture['q'][:, 2], original_v3=actual_v,
                latent_reference_states=b, predicted_q3=native_q, predicted_v3=native_v).items()})
    report = dict(hardware_commands_issued=False, observations_modified=False, parameters_refitted=False,
        state_resets=False, dense_output_or_observation_resampling=False, results=results,
        cause_identified=False, repair_validated=False, hardware_trial_allowed=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'reference_arrays.npz', **frozen)


if __name__ == '__main__':
    main()
