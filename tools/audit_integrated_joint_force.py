#!/usr/bin/env python3
"""Conditional rigid-joint force audit over original observation intervals.

Integral momentum changes avoid differentiating quantized velocity per frame.
Quadrature uses original endpoints; no observed state is interpolated/replaced.
A successful force regression is not a validated closed-loop trajectory model.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pinocchio as pin
from scipy.optimize import lsq_linear


def load(folder):
    rows = []
    with (folder / 'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row:
                continue
            if row['phase'] == 'sampling':
                rows.append(row)
            elif rows:
                if row['feedback_complete'] == '1' and row['observation_current'] == '1':
                    rows.append(row)
                break
    if not rows or any(row['feedback_complete'] != '1' for row in rows):
        raise ValueError('Healthy native sampling prefix required')
    epochs = np.array([row['observation_read_end_ns'] for row in rows], np.int64)
    if np.any(np.diff(epochs) <= 0):
        raise ValueError('Original observation epochs must advance')
    original = {name: np.array([[float(row[f'feedback_raw_{field}{j}']) for j in range(1, 7)] for row in rows])
                for name, field in (('q', 'position'), ('v', 'velocity'), ('tau', 'torque'))}
    original['t'] = (epochs - epochs[0]) * 1e-9
    manifest = json.loads((folder / 'manifest.json').read_text())
    plan = json.loads(Path(manifest['source_plan']).read_text())
    urdf = Path(plan['urdf_path'])
    if hashlib.sha256(urdf.read_bytes()).hexdigest() != plan['urdf_sha256']:
        raise ValueError('Original URDF changed')
    model = pin.buildModelFromUrdf(str(urdf))
    data = model.createData()
    mass, nonlinear = [], []
    for q, v in zip(original['q'], original['v']):
        qq, vv = np.r_[q, 0., 0.], np.r_[v, 0., 0.]
        matrix = pin.crba(model, data, qq).copy()[:6, :6]
        mass.append(.5 * (matrix + matrix.T))
        nonlinear.append(pin.nonLinearEffects(model, data, qq, vv).copy()[:6])
    return dict(**original, mass=np.array(mass), nonlinear=np.array(nonlinear),
                capture=str(folder.resolve()), sha256=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest())


def intervals(capture, span):
    t, v, q = capture['t'], capture['v'], capture['q']
    inputs, outputs, native_intervals = [], [], []
    for start in range(len(t) - span):
        stop = start + span
        vv, qq = v[start:stop + 1, 2], q[start:stop + 1, 2]
        displacement = qq[-1] - qq[0]
        direction = np.sign(displacement)
        # Do not fit a single-valued moving law to a static-friction plateau.
        if abs(displacement) < 4 * 25. / 65535. or not direction:
            continue
        if np.mean(direction * vv > .007) < .75 or np.any(direction * vv < -.007):
            continue
        if np.max(abs(v[start:stop + 1, [0, 1, 3, 4, 5]])) > .03:
            continue
        duration = t[stop] - t[start]
        h = np.diff(t[start:stop + 1])
        if duration <= 0 or np.any(h > .04):
            continue
        def mean_force(values):
            return float(np.sum(.5 * (values[:-1] + values[1:]) * h) / duration)
        # Conditional local constant mass over this short interval. Include
        # all observed coupled velocity increments, even on the held axes.
        matrix = .5 * (capture['mass'][start] + capture['mass'][stop])
        inertia_force = float(matrix[2] @ (v[stop] - v[start]) / duration)
        drive = capture['tau'][start:stop + 1, 2] - capture['nonlinear'][start:stop + 1, 2]
        inputs.append([inertia_force, 1., direction, mean_force(vv)])
        outputs.append(mean_force(drive))
        native_intervals.append([start, stop])
    if not inputs:
        raise ValueError(f'No qualified moving intervals at span{span}: {capture["capture"]}')
    return np.array(inputs), np.array(outputs), native_intervals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--captures', type=Path, nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    captures = [load(path) for path in args.captures]
    results = []
    for span in (2, 4, 8):
        x, y, _ = intervals(captures[0], span)
        scale = np.maximum(np.linalg.norm(x, axis=0), 1e-12)
        singular = np.linalg.svd(x / scale, compute_uv=False)
        # Bounds are identification search bounds, not hardware ratings.
        lo, hi = np.array([.01, -5., 0., 0.]), np.array([5., 5., 10., 50.])
        fit = lsq_linear(x / scale, y, bounds=(lo * scale, hi * scale))
        coefficients = fit.x / scale
        assessments = []
        for index, capture in enumerate(captures):
            try:
                xx, yy, native = intervals(capture, span)
            except ValueError as error:
                assessments.append(dict(capture=capture['capture'], held_out=index > 0, qualified=False, reason=str(error)))
                continue
            residual = yy - xx @ coefficients
            assessments.append(dict(capture=capture['capture'], held_out=index > 0, qualified=True,
                                    interval_count=len(yy), native_row_intervals=native,
                                    residual_nm_p50_p95=np.percentile(abs(residual), [50, 95]).tolist(),
                                    residual_rms_nm=float(np.sqrt(np.mean(residual ** 2)))))
        results.append(dict(span_frames=span, coefficient_order=['nominal_inertia_scale', 'offset_nm', 'kinetic_coulomb_nm', 'viscous_nm_s_rad'],
                            coefficients=coefficients.tolist(), fit_success=bool(fit.success),
                            search_bound_reached=bool(np.any(abs(coefficients - lo) < 1e-6) or np.any(abs(coefficients - hi) < 1e-6)),
                            scaled_design_condition_number=float(singular[0] / singular[-1]), captures=assessments))
    report = dict(hardware_commands_issued=False, measured_states_modified=False,
                  physical_plant_validated=False, new_controller_approved=False,
                  training_capture=captures[0]['capture'], results=results,
                  original_sampling_prefix_sha256={c['capture']: c['sha256'] for c in captures},
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  limitations=['Motor reported torque is not an independently measured output torque.',
                               'Momentum regression assumes locally constant nominal coupled inertia; reflected motor inertia and compliance are unknown.',
                               'Moving intervals are overlapping correlated observations, not independent trials.',
                               'Native velocity, torque and decoder timing retain their original uncertainty.',
                               'Static breakaway and velocity weakening are not identified by this moving-force regression.',
                               'Cross-capture consistency is necessary evidence but cannot certify a new closed-loop response.'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    for result in results:
        print(json.dumps({**result, 'captures': [{k: v for k, v in c.items() if k != 'native_row_intervals'} for c in result['captures']]}), flush=True)


if __name__ == '__main__':
    main()
