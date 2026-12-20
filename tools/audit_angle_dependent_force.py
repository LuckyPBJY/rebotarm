#!/usr/bin/env python3
"""Test a frozen angle-periodic force term before adding physical complexity.

Use disjoint intervals of original observations; no state interpolation or
replacement. Fit FIRST capture only, test fixed coefficients on the other
captures. Candidate periods are hypotheses derived from queried gear/pole
numbers, not an assertion that a particular cogging harmonic exists.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

from fit_timed_friction_model import load, POSITION_CODE, VELOCITY_CODE


def intervals(capture, duration, angular_frequency, rotor_inertia):
    t, q = capture['t'], capture['q']; v = capture['v'].copy()
    v[:, :3] += VELOCITY_CODE / 2.  # Diagnostic feature only, native data kept.
    x, y, row_ranges = [], [], []; last_end = -1
    for begin in range(len(t)):
        if begin < last_end:
            continue
        end = int(np.searchsorted(t, t[begin] + duration))
        if end >= len(t):
            break
        dq = q[end, 2] - q[begin, 2]; direction = np.sign(dq)
        vv = v[begin:end + 1, 2]; h = np.diff(t[begin:end + 1]); elapsed = t[end] - t[begin]
        if (abs(dq) < 4 * POSITION_CODE or np.mean(direction * vv > .007) < .75
                or np.any(direction * vv < -.007) or max(h) > .04
                or np.max(abs(v[begin:end + 1, [0, 1, 3, 4, 5]])) > .04):
            continue
        def average(values):
            return float(np.sum(.5 * (values[:-1] + values[1:]) * h) / elapsed)
        matrix = .5 * (capture['mass'][begin] + capture['mass'][end])
        body_force = float(matrix[2] @ (v[end] - v[begin]) / elapsed)
        rotor_force = rotor_inertia * (v[end, 2] - v[begin, 2]) / elapsed
        phase = angular_frequency * q[begin:end + 1, 2]
        x.append([body_force, 1., direction, direction * average(np.exp(-(vv / .02) ** 2)),
            average(vv), average(np.cos(phase)), average(np.sin(phase))])
        y.append(average(capture['tau'][begin:end + 1, 2] - capture['nonlinear'][begin:end + 1, 2]) - rotor_force)
        row_ranges.append([begin, end]); last_end = end
    return np.array(x).reshape(-1, 7), np.array(y), row_ranges


def fit(x, y, harmonic):
    columns = 7 if harmonic else 5
    design = x[:, :columns]; scale = np.maximum(np.linalg.norm(design, axis=0), 1e-12)
    lo = np.array([.1, -3., 0., 0., 0., -3., -3.])[:columns]
    hi = np.array([3., 3., 5., 5., 20., 3., 3.])[:columns]
    result = lsq_linear(design / scale, y, bounds=(lo * scale, hi * scale), tol=1e-12)
    return result.x / scale, dict(success=bool(result.success),
        scaled_condition_number=float(np.linalg.cond(design / scale)),
        bound_reached=bool(np.any(abs(result.x / scale - lo) < 1e-6) or np.any(abs(result.x / scale - hi) < 1e-6)))


def rms(values):
    return float(np.sqrt(np.mean(values ** 2)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--query', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args(); query = json.loads(a.query.read_text())
    if not query['readonly_parameter_query_complete'] or query['error']:
        raise ValueError('Actual complete driver readback required')
    values = {r['name']: r['value'] for r in query['values'] if r['joint'] == 3 and not r['error']}
    gear, poles = values['Gr'], values['NPP']; rotor = values['Inertia'] * gear ** 2
    captures = [load(path) for path in a.captures]; results = []
    for angular_frequency in (gear * poles, 2 * gear * poles):
        spans = []
        for duration in (.04, .08, .16):
            datasets = [intervals(c, duration, angular_frequency, rotor) for c in captures]
            x, y, _ = datasets[0]
            if len(y) < 21:
                spans.append(dict(duration_s=duration, sufficient_training_intervals=False, training_intervals=len(y)))
                continue
            base, base_info = fit(x, y, False); harmonic, harmonic_info = fit(x, y, True)
            cases = []
            for i, (capture, (xx, yy, rows)) in enumerate(zip(captures, datasets)):
                if len(yy) < 10:
                    cases.append(dict(capture=capture['folder'], held_out=i > 0, sufficient_intervals=False, intervals=len(yy)))
                    continue
                baseline_rms = rms(yy - xx[:, :5] @ base); candidate_rms = rms(yy - xx @ harmonic)
                cases.append(dict(capture=capture['folder'], held_out=i > 0, sufficient_intervals=True,
                    intervals=len(yy), original_row_intervals=rows,
                    baseline_force_rms_nm=baseline_rms, frozen_harmonic_force_rms_nm=candidate_rms,
                    fractional_rms_reduction=1. - candidate_rms / baseline_rms,
                    minimum_20percent_improvement=candidate_rms <= .8 * baseline_rms))
            supported = all(c.get('sufficient_intervals') and c.get('minimum_20percent_improvement') for c in cases[1:])
            spans.append(dict(duration_s=duration, sufficient_training_intervals=True,
                baseline_parameters=base.tolist(), harmonic_parameters=harmonic.tolist(),
                baseline_fit=base_info, harmonic_fit=harmonic_info,
                fixed_candidate_improves_every_validation_capture_20percent=supported, cases=cases))
        results.append(dict(candidate_angular_frequency_rad_inverse=angular_frequency,
            candidate_output_angle_period_deg=360. / angular_frequency, spans=spans,
            supported_on_two_or_more_spans=sum(s.get('fixed_candidate_improves_every_validation_capture_20percent', False) for s in spans) >= 2))
    report = dict(hardware_commands_issued=False, native_observations_modified=False,
        own_state_physical_rollout=False, purpose='Independent force-feature screening only, before adding a new torque term.',
        candidates_are_actual_cogging_frequencies=False, parameter_fit_capture=captures[0]['folder'],
        criterion_declared_before_evaluation='At least20% frozen force-RMS improvement on every other capture at two or more interval spans.',
        candidate_supported=any(r['supported_on_two_or_more_spans'] for r in results),
        results=results, cause_identified=False, controller_repair_validated=False, hardware_trial_allowed=False,
        evidence_sha256={str(a.query.resolve()): hashlib.sha256(a.query.read_bytes()).hexdigest()},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        limitations=['These are conditional force regressions, not fault reproductions.',
            'Nominal link dynamics, drive-estimated rotor inertia and motor-reported torque are uncalibrated assumptions.',
            'Native decoder times are not physical sample timestamps.',
            'Periods with insufficient intervals cannot establish or exclude a harmonic.',
            'Candidate phase assumes unchanged motor-coordinate zero across the historical captures.',
            'Unseen electrical/mechanical harmonics, history-dependent resistance and output-shaft motion remain unresolved.',
            'The captures have been reused for model development; this is not statistically fresh validation.'])
    a.output.parent.mkdir(parents=True, exist_ok=True); a.output.write_text(json.dumps(report, indent=2) + '\n')
    for r in results:
        print(r['candidate_angular_frequency_rad_inverse'], 'supported', r['supported_on_two_or_more_spans'])
        for span in r['spans']:
            print(span['duration_s'], [(Path(c['capture']).name, round(c.get('fractional_rms_reduction', 0.), 3)) for c in span.get('cases', [])])


if __name__ == '__main__':
    main()
