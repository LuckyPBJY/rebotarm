#!/usr/bin/env python3
"""Replay IK candidate outputs through the existing real-arm command law.

Physical feedback remains fixed; only reference-generation effects are measured.
Both arms use the previously tested continuous limit guard, so the comparison
isolates the additional IK candidate. No device interfaces are constructed.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import h5py
import meshcat.transformations as tf
import numpy as np
import pinocchio as pin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.joint_controller import Command, JointController


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episode', type=Path, required=True)
    ap.add_argument('--telemetry', type=Path, required=True)
    ap.add_argument('--ik-replay', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    with h5py.File(args.episode) as f:
        s = f['streams/state']
        start, end = int(f.attrs['start_mono_ns']), int(f.attrs['end_mono_ns'])
        meta = json.loads(f.attrs['controller_live'])
        ns = s['t_mono_ns'][:]
        t = (ns - start) / 1e9
        measured = s['obs/qpos'][:, :6]
        velocity = s['obs/qvel'][:, :6]
        target = s['action/qpos'][:, :6]
        recorded = s['cmd/qpos'][:, :6]
        recorded_v, recorded_ff = s['cmd/vel_ff'][:], s['cmd/tau_ff'][:]
        following = s['flags/clutch_active'][:].astype(bool)
        frozen, returning = s['flags/frozen'][:].astype(bool), s['flags/returning'][:].astype(bool)
        valid = s['target/valid'][:].astype(bool)
        goal, quat = s['target/ee_pos'][:], s['target/ee_quat'][:]
    if meta['gravity_ff_scale'] != 0:
        raise ValueError('This replay requires recorded gravity feedforward disabled')
    with args.telemetry.open() as source:
        next(source)
        telemetry = [r for r in csv.DictReader(source) if start - 50_000_000 <= int(r['t_mono_ns']) <= end + 50_000_000]
    stamps = np.array([int(r['t_mono_ns']) for r in telemetry], dtype=np.int64)
    nearest = np.searchsorted(stamps, ns).clip(0, len(stamps) - 1)
    left = np.maximum(nearest - 1, 0)
    nearest = np.where(abs(stamps[left] - ns) < abs(stamps[nearest] - ns), left, nearest)
    if max(abs(stamps[nearest] - ns)) > 15_000_000:
        raise ValueError('Cannot match telemetry within 15ms')
    dt = np.array([float(telemetry[i]['dt']) for i in nearest])
    motion = np.array([bool(int(telemetry[i]['tracking_motion_requested'])) for i in nearest])
    ik = np.load(args.ik_replay)
    rows = np.searchsorted(t, ik['t'])
    if not np.allclose(t[rows], ik['t'], rtol=0, atol=1e-8):
        raise ValueError('IK and execution source timelines differ')
    if not np.array_equal(ns[rows], ik['t_mono_ns']):
        raise ValueError('IK and execution absolute timestamps differ')
    candidate_target = target.copy()
    candidate_target[rows] = ik['sequential_candidate']
    model = pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
    data = model.createData()
    idx = [model.joints[model.getJointId(n)].idx_q for n in C.ARM_JOINT_NAMES]
    frame_id = model.getFrameId(C.TCP_FRAME_NAME)
    report = {}
    active = following & ~frozen & ~returning & valid
    continuous = active[1:] & active[:-1]
    arrays = dict(t=t, goal=goal, active=active, fixed_measured=measured)
    for name, targets in [('limit_guard_only', target), ('ik_and_limit_guard', candidate_target)]:
        jc = JointController(6, kp=meta['kp'], kd=meta['kd'], ki=meta['ki'],
            vmax=meta['shaper_vmax'][0], omega=meta['shaper_omega'],
            amax=meta['shaper_amax'], jmax=meta['shaper_jmax'],
            smooth_velocity_limit=meta['smooth_velocity_limit'],
            dynamic_friction_rate=meta['dynamic_friction_rate_nm_s'],
            friction_comp=meta['friction_comp'], friction_fc=meta['friction_fc'],
            friction_ke=meta['friction_ke'], friction_kv=meta['friction_kv'],
            friction_rate=meta['friction_rate'], integral_deadband=meta['integral_deadband_rad'],
            rest_gate_enable=meta['rest_gate'], hold_release_rate=meta['hold_release_rate_nm_s'],
            enable_hold_transfer=meta['hold_transfer'],
            joint_lower=C.ARM_LOWER, joint_upper=C.ARM_UPPER, continuous_limit_guard=True)
        jc.reset(recorded[0])
        jc.hold_bias = np.array(meta['hold_bias_nm'], dtype=float)
        jc._fric_static = recorded_ff[0] - jc.hold_bias
        jc._last_command = Command(recorded[0].copy(), recorded_v[0].copy(), jc.kp.copy(), jc.kd.copy(), recorded_ff[0].copy())
        p, v, emergency = [recorded[0].copy()], [recorded_v[0].copy()], 0
        for i in range(1, len(t)):
            before = bool((following[i-1] and not frozen[i-1]) or returning[i-1])
            now = bool((following[i] and not frozen[i]) or returning[i])
            if before and not now:
                jc.enter_hold(measured[i])
            elif now and not before:
                jc.resume_tracking(measured[i])
            jc.set_tracking_motion(bool(returning[i] or (now and motion[i])))
            cmd = jc.step(targets[i], measured[i], float(dt[i]), velocity[i])
            p.append(cmd.pos.copy())
            v.append(cmd.vel.copy())
            emergency += int(jc.limit_guard_emergency)
        p, v = np.asarray(p), np.asarray(v)
        xyz, angle = [], []
        for i, q in enumerate(p):
            state = pin.neutral(model)
            state[idx] = q
            pin.forwardKinematics(model, data, state)
            pin.updateFramePlacements(model, data)
            pose = data.oMf[frame_id]
            xyz.append(pose.translation.copy())
            target_rotation = tf.quaternion_matrix(quat[i])[:3, :3]
            angle.append(np.degrees(np.linalg.norm(pin.log3(pose.rotation.T @ target_rotation))))
        xyz, angle = np.asarray(xyz), np.asarray(angle)
        end = np.minimum(np.searchsorted(t, t + .24), len(t) - 1)
        bad = np.r_[0, np.cumsum(~active)]
        windows = (bad[end+1] - bad[np.arange(len(t))] == 0) & (t[end] - t >= .20)
        gd, rd = goal[end] - goal, xyz[end] - xyz
        direction_valid = windows & (np.linalg.norm(gd, axis=1) > .005) & (np.linalg.norm(rd, axis=1) > .005)
        opposite = direction_valid & (np.einsum('ij,ij->i', gd, rd) < 0)
        report[name] = dict(
            tcp_reference_error_mm_p50_p95_max=np.percentile(np.linalg.norm(xyz[active] - goal[active], axis=1)*1000, [50, 95, 100]).tolist(),
            rotation_reference_error_deg_p50_p95_max=np.percentile(angle[active], [50, 95, 100]).tolist(),
            reference_max_step_deg=float(np.degrees(abs(np.diff(p, axis=0))[continuous]).max()),
            max_velocity_rad_s=float(abs(v).max()),
            max_velocity_disagreement_rad_s=float(abs(np.diff(p, axis=0)/dt[1:, None] - v[1:])[continuous].max()),
            hard_bound_violations=int(np.sum(np.any((p < C.ARM_LOWER-1e-9) | (p > C.ARM_UPPER+1e-9), axis=1))),
            valid_direction_windows=int(direction_valid.sum()),
            opposite_direction_windows=int(opposite.sum()),
            emergency_rows=emergency, nonfinite=int(np.sum(~np.isfinite(np.c_[p, v]))))
        arrays[name] = p
        arrays[name + '_tcp'] = xyz
        arrays[name + '_direction_valid'] = direction_valid
        arrays[name + '_opposite'] = opposite
    common = arrays['limit_guard_only_direction_valid'] & arrays['ik_and_limit_guard_direction_valid']
    paired_direction = dict(common_windows=int(common.sum()), **{
        n: int((arrays[n+'_opposite'] & common).sum())
        for n in ('limit_guard_only', 'ik_and_limit_guard')})
    # This is an assessment, not a criterion for automatic promotion.
    result = dict(source=str(args.episode), input_controller_live=meta,
        comparisons=report, paired_direction_windows=paired_direction,
        numerical_checks_passed=all(x['nonfinite'] == 0 and x['emergency_rows'] == 0
            and x['hard_bound_violations'] == 0
            and x['max_velocity_rad_s'] <= .600001 and x['max_velocity_disagreement_rad_s'] < 1e-7 for x in report.values()),
        hardware_validated=False, promoted=False,
        limitations=[
            'Measured feedback and follow/release/motion-intent history are fixed recorded inputs.',
            'Overlapping direction windows are diagnostic samples, not independent physical incidents.',
            'These are model-based reference errors, not predicted measured-arm motion or physical sag.',
            'Quaternion inputs in HDF5 use w,x,y,z; no state interpolation is used.'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'execution_replay.json').write_text(json.dumps(result, indent=2)+'\n')
    np.savez_compressed(args.output/'execution_arrays.npz', **arrays)
    print(json.dumps(result, indent=2))
    return int(not result['numerical_checks_passed'])


if __name__ == '__main__':
    raise SystemExit(main())
