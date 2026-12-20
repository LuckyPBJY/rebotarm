#!/usr/bin/env python3
"""Separate observed breakaway evidence from an unverified physical cause.

Read original native positions, velocities, torques and SDK commands only.
Position secants and torque differences are derived diagnostics, never states
for the controller or replacement observations. No hardware imports or calls.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from fit_timed_friction_model import load, POSITION_CODE


def preceding_index(t, end, duration):
    """An actual observation at least duration before end; no resampling."""
    return int(np.searchsorted(t, t[end] - duration, side='right') - 1)


def position_interval(capture, begin, end):
    t, q = capture['t'], capture['q'][:, 2]
    dt = float(t[end] - t[begin]); dq = float(q[end] - q[begin])
    # Include one whole quantization code plus float32 decoding roundoff.
    uncertainty = POSITION_CODE + 2e-6
    return dict(first_original_row=begin, last_original_row=end,
        first_s=float(t[begin]), last_s=float(t[end]), elapsed_s=dt,
        displacement_deg=float(np.degrees(dq)), position_secant_rad_s=dq / dt,
        minimum_absolute_secant_with_code_uncertainty_rad_s=max(0., abs(dq) - uncertainty) / dt)


def assess(capture):
    t = capture['t']; q, v, tau = (capture[k][:, 2] for k in ('q', 'v', 'tau'))
    # Nominal NLE is explicit here; no independently verified gravity model.
    effort = tau - capture['nonlinear'][:, 2]
    stop = int(np.searchsorted(t, capture['original_first_stop_s']))
    direction = int(np.sign(v[stop])); intervals = []
    for duration in (.02, .04, .08, .16, .32):
        start = preceding_index(t, stop, duration)
        if start >= 0:
            intervals.append(dict(requested_minimum_span_s=duration,
                **position_interval(capture, start, stop)))
    static = []
    for end in np.flatnonzero((t >= t[stop] - 1.5) & (t < t[stop])):
        start = preceding_index(t, end, .12)
        if start < 0:
            continue
        if (np.ptp(q[start:end + 1]) <= 2 * POSITION_CODE + 2e-6
                and np.max(abs(v[start:end + 1])) <= .025):
            static.append(end)
    plateau = None
    if static:
        peak = int(max(static, key=lambda i: direction * effort[i]))
        plateau = dict(original_row=peak, time_s=float(t[peak]),
            original_position_rad=float(q[peak]), original_velocity_rad_s=float(v[peak]),
            original_motor_reported_torque_nm=float(tau[peak]),
            directional_effort_minus_nominal_nle_nm=float(direction * effort[peak]),
            torque_drop_to_stop_nm=float(direction * (tau[peak] - tau[stop])),
            nominal_nle_change_to_stop_nm=float(capture['nonlinear'][stop, 2] - capture['nonlinear'][peak, 2]),
            original_position_travel_to_stop_deg=float(np.degrees(q[stop] - q[peak])),
            interpretation='Near-stationary effort precedes faster motion with lower reported drive; resistance change, hidden energy, coupling, and torque measurement error are not uniquely separated.')
    commands = capture['command']; selected = np.searchsorted(capture['command_t'], t[:stop + 1], side='right') - 1
    spring = commands[selected, 2] * (commands[selected, 0] - q[:stop + 1])
    return dict(capture=capture['folder'], original_prefix_sha256=capture['source_sha256'],
        first_native_speed_stop_s=float(t[stop]), original_native_stop_velocity_rad_s=float(v[stop]),
        stop_direction=direction, original_position_intervals=intervals,
        position_confirms_motion_faster_than_encoded_reference=any(
            interval['minimum_absolute_secant_with_code_uncertainty_rad_s'] >
            max(abs(commands[selected, 1])) for interval in intervals),
        maximum_encoded_reference_velocity_rad_s=float(max(abs(commands[selected, 1]))),
        maximum_recorded_position_spring_effort_nm=float(max(abs(spring))),
        pre_stop_plateau=plateau,
        original_post_stop=position_interval(capture, stop, len(t) - 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    cases = [assess(load(path, post_stop_s=2.)) for path in args.captures]
    report = dict(hardware_commands_issued=False, native_observations_modified=False,
        inferred_state_substitutions=False, cause_identified=False,
        controller_repair_validated=False, hardware_trial_allowed=False, cases=cases,
        observations_supported=[
            'Position increments independently check whether fast movement is only a velocity-channel spike.',
            'A MIT reference-velocity field is a feedforward input, not an output-speed constraint.',
            'A growing position error produces spring torque even when reference velocity is small.'],
        unresolved_alternatives=[
            'Static-to-kinetic resistance changes versus an unobserved compliant energy release.',
            'Motor-reported torque versus calibrated mechanical output torque.',
            'Nominal gravity/assembly parameters versus actual payload and hidden friction states.'],
        limitations=[
            'Position bounds cover code quantization and float decoding; physical motor sample epochs remain unknown.',
            'Secants are interval averages, not instantaneous speed measurements.',
            'Nominal NLE subtraction does not independently measure actual friction.',
            'No model or repair is accepted from this evidence audit alone.'],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
