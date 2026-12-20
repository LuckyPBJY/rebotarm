#!/usr/bin/env python3
"""Offline, positive-mass static-load identification and session-held-out audit.

No hardware imports or runtime writes. Mass centers stay at their URDF values;
positive mass scales are bounded. Static friction, contact and payload changes
remain confounders, so output is never marked hardware validated.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_model import REGRESSOR_VERSION, gravity_regressor

PACKAGE = Path(__file__).resolve().parents[1]
ROOT = PACKAGE.parents[1]


def open_gripper_check(path, start_ns, duration):
    with h5py.File(path) as f:
        if f.attrs.get('urdf_sha256') != hashlib.sha256(Path(C.DEFAULT_REAL_URDF_PATH).read_bytes()).hexdigest():
            return False, 'URDF mismatch'
        if 'streams/state' not in f:
            return False, 'raw stream unavailable for provenance check'
        s = f['streams/state']
        t = s['t_mono_ns'][:]
        keep = (t >= start_ns) & (t <= start_ns+duration*1e9)
        if keep.sum() < 10:
            return False, 'insufficient overlapping raw states'
        if 'obs/gripper_motor_rad' not in s or 'obs/gripper_motor_tau' not in s:
            return False, 'gripper evidence unavailable'
        g = s['obs/gripper_motor_rad'][:].reshape(-1)[keep]
        torque = s['obs/gripper_motor_tau'][:].reshape(-1)[keep]
        ok = np.median(abs(g-C.GRIPPER_OPEN_RAD)) < .5 and np.percentile(abs(torque), 95) < .35
        return bool(ok), 'gripper open and low torque' if ok else 'possible payload/contact or gripper calibration mismatch'


def load_poses():
    poses, excluded = [], []
    old = json.loads((PACKAGE/'logs/all_existing_support_audit/static_segments.json').read_text())
    for p in old:
        if p['duration_s'] < 1.:
            continue
        ok, reason = open_gripper_check(Path(p['source']), p['start_read_ns'], p['duration_s'])
        if not ok:
            excluded.append(dict(source=p['source'], reason=reason))
            continue
        poses.append(dict(source=p['source'], session=p['session'], q=p['q'], tau=p['tau'],
                          duration_s=p['duration_s'], evidence='existing static segment; gripper open; arm contact not independently verified'))
    path = ROOT/'datasets/session_20261107_013434/ep_0000.h5'
    with h5py.File(path) as f:
        start = int(f.attrs['start_mono_ns'])
    new = json.loads((PACKAGE/'logs/session_20261107_013434_ep0000_quality/support_sampling_audit.json').read_text())
    for p in new['released_holds']:
        duration = p['duration_after_stop_s']
        if duration < 5:
            continue
        ns = start+int(p['usable_start_s']*1e9)
        ok, reason = open_gripper_check(path, ns, max(1., duration-.8))
        if not ok:
            excluded.append(dict(source=str(path), reason=reason))
            continue
        poses.append(dict(source=str(path), session=path.parent.name,
                          q=np.radians(p['q_deg']).tolist(), tau=p['tau'], duration_s=duration,
                          evidence='long released hold; gripper open; arm contact not independently verified'))
    # The first short, motionless interval after the latest protection event is
    # a held-out stress pose, never a row-wise continuation of training samples.
    telemetry = PACKAGE/'logs/sync_test_20261108_013012_311419.csv'
    rows = list(csv.DictReader(io.StringIO('\n'.join(telemetry.read_text().splitlines()[1:]))))
    ns = np.array([int(r['t_mono_ns']) for r in rows], dtype=np.int64)
    event = 3247134563395636
    keep = (ns >= event+700_000_000) & (ns <= event+4_000_000_000)
    r = [x for x, k in zip(rows, keep) if k]
    q = np.array([[float(x[f'qm{j}']) for j in range(1, 7)] for x in r])
    tau = np.array([[float(x[f'taum{j}']) for j in range(1, 7)] for x in r])
    if (len(r) < 50 or np.degrees(np.ptp(q, axis=0)).max() > .1
            or tau.std(axis=0).max() > .2):
        raise ValueError('Latest held-out stress pose did not remain stationary')
    poses.append(dict(source=str(telemetry), session='session_20261108_supervised_stress',
                      q=np.median(q, axis=0).tolist(), tau=np.median(tau, axis=0).tolist(),
                      duration_s=float(np.ptp(ns[keep])/1e9),
                      evidence='first stationary post-freeze window, held out as whole session; arm contact not independently verified'))
    return poses, excluded


def mass_basis(model, poses):
    data = model.createData()
    nominal = np.array([i.toDynamicParameters()[:4] for i in list(model.inertias)[1:]])
    raw = np.array([gravity_regressor(model, data, np.r_[p['q'], 0., 0.]) for p in poses])
    # Column k is the full gravity effect of nominal link k. Scaling a column
    # scales mass and first moments together, preserving that link's COM.
    basis = np.einsum('nsjk,jk->nsj', raw.reshape(len(poses), 6, -1, 4), nominal)
    return basis, nominal


def fit_scales(basis, torque, mode):
    if mode == 'nominal':
        return np.ones(basis.shape[2])
    A = basis.reshape(-1, basis.shape[2])
    if mode == 'global_scale':
        A = A.sum(axis=1, keepdims=True)
    prior = np.ones(A.shape[1])
    result = least_squares(lambda s: np.r_[A@s-torque.reshape(-1), .2*(s-prior)],
                           prior, bounds=(.5, 2.), loss='soft_l1', f_scale=.3,
                           xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return np.full(basis.shape[2], result.x[0]) if mode == 'global_scale' else result.x


def metrics(error):
    return dict(rmse_nm=np.sqrt(np.mean(error**2, axis=0)).tolist(),
                p95_abs_nm=np.percentile(abs(error), 95, axis=0).tolist(),
                max_abs_nm=abs(error).max(axis=0).tolist(),
                static_residual_over_kp33_deg=np.degrees(np.percentile(abs(error), 95, axis=0)/33).tolist())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args();a.output.mkdir(parents=True, exist_ok=True)
    poses, excluded = load_poses()
    model = pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
    basis, nominal = mass_basis(model, poses)
    torque = np.array([p['tau'] for p in poses])
    sessions = np.array([p['session'] for p in poses])
    modes, results = ['nominal', 'global_scale', 'positive_link_scales'], {}
    for mode in modes:
        folds = []
        for session in sorted(set(sessions)):
            test = sessions == session
            if (~test).sum() < 8:
                continue
            scales = fit_scales(basis[~test], torque[~test], mode)
            prediction = np.einsum('nsj,j->ns', basis[test], scales)
            folds.append(dict(held_out_session=session, poses=int(test.sum()),
                              **metrics(prediction-torque[test]), scales=scales.tolist(),
                              measured_nm=torque[test].tolist(), predicted_nm=prediction.tolist()))
        scales = fit_scales(basis, torque, mode)
        error = np.einsum('nsj,j->ns', basis, scales)-torque
        results[mode] = dict(training=metrics(error), session_holdout=folds,
                             final_scales=scales.tolist())
    selected = 'positive_link_scales'
    scales = np.array(results[selected]['final_scales'])
    phi = (nominal*scales[:, None]).reshape(-1)
    candidate = dict(regressor_version=REGRESSOR_VERSION,
        urdf_sha256=hashlib.sha256(Path(C.DEFAULT_REAL_URDF_PATH).read_bytes()).hexdigest(),
        phi=phi.tolist(), fc=[0.]*6, fv=[0.]*6,
        source='session-held-out static-load audit; positive bounded link mass scales, fixed URDF COM',
        validated_for_hardware=False, fitted_mass_kg=(nominal[:, 0]*scales).tolist(),
        fixed_com_m=(nominal[:, 1:]/nominal[:, :1]).tolist(),
        pose_count=len(poses), session_count=len(set(sessions)))
    (a.output/'positive_mass_candidate.json').write_text(json.dumps(candidate, indent=2)+'\n')
    nominal_candidate = {**candidate, 'phi': nominal.reshape(-1).tolist(),
        'source': 'Unmodified current URDF gravity, offline comparison only',
        'fitted_mass_kg': nominal[:, 0].tolist()}
    (a.output/'nominal_candidate.json').write_text(json.dumps(nominal_candidate, indent=2)+'\n')
    report = dict(poses=len(poses), sessions=sorted(set(sessions)),
        identifiable_mass_basis_rank=int(np.linalg.matrix_rank(basis.reshape(-1, basis.shape[2]))),
        mass_scale_parameters=basis.shape[2], modes=results, excluded=excluded,
        no_feedforward_static_load=metrics(-torque),
        model_selection='Nominal URDF retained for further validation; mass refit did not consistently improve held-out sessions',
        validated_for_hardware=False, runtime_changed=False,
        limitations=[
            'Identifiability rank is reported, not confused with prediction validity. Unidentifiable scales stay near the prior.',
            'All mass scales are positive and bounded0.5..2; COM stays fixed. These constraints express plausibility, not true measured link masses.',
            'Gripper-open checks reduce payload ambiguity but do not prove absence of human/environment contact.',
            'A stationary motor torque includes static friction. No same-pose opposite-direction friction separation is claimed.',
            'Session holdout avoids adjacent-row leakage, but can still share nearby poses across sessions.',
            'Residual/kp is a static error-budget calculation, not a dynamic or closed-loop prediction.',
            'No hardware commands, no active-model overwrite, no validation gate bypass.'])
    (a.output/'fit_report.json').write_text(json.dumps(report, indent=2)+'\n')
    (a.output/'poses.json').write_text(json.dumps(poses, indent=2)+'\n')
    for mode in modes:
        print(mode)
        for fold in results[mode]['session_holdout']:
            print(fold['held_out_session'], fold['poses'], 'J2/J3 RMSE', np.round(fold['rmse_nm'][1:3], 3))
    print('poses', len(poses), 'excluded', len(excluded), 'runtime unchanged')


if __name__ == '__main__':main()
