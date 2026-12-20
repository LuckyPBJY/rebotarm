#!/usr/bin/env python3
"""Offline matched-seed and sequential IK comparisons on stored TCP goals.

No device construction. Replay cadence is the stored state cadence, not the
unrecorded IK thread schedule; sequential results are candidate experiments.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import h5py
import meshcat.transformations as tf
import numpy as np
import pinocchio as pin
import placo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.ik_step_guard import IKStepGuard


def build():
    robot = placo.RobotWrapper(C.DEFAULT_REAL_URDF_PATH)
    robot.state.q[:7] = [0, 0, 0, 0, 0, 0, 1]
    robot.state.q[7:] = C.Q_INIT.copy()
    robot.update_kinematics()
    solver = placo.KinematicsSolver(robot)
    solver.mask_fbase(True)
    solver.enable_joint_limits(True)
    solver.dt = .02
    task = solver.add_frame_task(C.TCP_FRAME_NAME, robot.get_T_world_frame(C.TCP_FRAME_NAME))
    task.configure('right_arm', 'soft', 1.)
    manip = solver.add_manipulability_task(C.TCP_FRAME_NAME, 'both', 1.)
    manip.configure('manipulability', 'soft', C.IK_MANIPULABILITY_WEIGHT)
    if C.IK_QP_REGULARIZATION:
        solver.problem.regularization = C.IK_QP_REGULARIZATION
    if C.IK_REGULARIZATION_WEIGHT:
        solver.add_kinetic_energy_regularization_task(C.IK_REGULARIZATION_WEIGHT)
    if C.IK_VELOCITY_LIMIT is not None:
        raise ValueError('Replay requires the current unlimited baseline')
    guard = IKStepGuard(solver, robot, C.ARM_JOINT_NAMES, C.ARM_LOWER,
                        C.ARM_UPPER, C.DEFAULT_MAX_JOINT_STEP_RAD)
    return robot, solver, task, guard


def percentiles(values):
    return np.percentile(values, [50, 95, 100]).tolist() if len(values) else []


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episode', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    with h5py.File(args.episode) as f:
        state = f['streams/state']
        ns = state['t_mono_ns'][:]
        t = (ns - int(f.attrs['start_mono_ns'])) / 1e9
        targets = state['target/ee_pos'][:]
        quats = state['target/ee_quat'][:]
        recorded = state['action/qpos'][:, :6]
        active = (state['flags/clutch_active'][:].astype(bool)
                  & ~state['flags/frozen'][:].astype(bool)
                  & ~state['flags/returning'][:].astype(bool)
                  & state['target/valid'][:].astype(bool))
    usable = active.copy()
    usable[0] = False
    usable[1:] &= active[:-1]
    usable &= np.isfinite(np.c_[targets, quats, recorded]).all(axis=1)
    rows = np.flatnonzero(usable)
    if not len(rows):
        raise ValueError('No valid consecutive following samples to replay')
    results = {}
    arrays = dict(t=t[rows], t_mono_ns=ns[rows], recorded=recorded[rows])
    for sequential in (False, True):
        mode = 'sequential' if sequential else 'matched_seed'
        outputs = {}
        mode_stats = {}
        for guarded in (False, True):
            robot, solver, task, guard = build()
            jacobian_data = robot.model.createData()
            frame_id = robot.model.getFrameId(C.TCP_FRAME_NAME)
            qi = guard.q_indices
            positions, steps, errors, angles, retried, rejected, times, sigma = [], [], [], [], [], [], [], []
            previous_row = -2
            previous = None
            raw_failures = 0
            for i in rows:
                seed = (previous if sequential and i == previous_row + 1
                        else recorded[i - 1]).copy()
                robot.state.q[qi] = seed
                robot.state.qd[:] = 0.
                robot.state.qdd[:] = 0.
                robot.update_kinematics()
                goal = tf.quaternion_matrix(quats[i])
                goal[:3, 3] = targets[i]
                task.T_world_frame = goal
                begin = time.perf_counter_ns()
                if guarded:
                    guard.solve(True)
                else:
                    try:
                        solver.solve(True)
                    except RuntimeError:
                        raw_failures += 1
                        robot.state.q[qi] = seed
                times.append((time.perf_counter_ns() - begin) / 1e6)
                q = robot.state.q[qi].copy()
                positions.append(q)
                steps.append(np.max(abs(q - seed)))
                robot.update_kinematics()
                fk = robot.get_T_world_frame(C.TCP_FRAME_NAME)
                errors.append(np.linalg.norm(fk[:3, 3] - goal[:3, 3]) * 1000)
                angles.append(np.degrees(np.linalg.norm(pin.log3(fk[:3, :3].T @ goal[:3, :3]))))
                jacobian = pin.computeFrameJacobian(
                    robot.model, jacobian_data, robot.state.q, frame_id,
                    pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, guard.v_indices]
                sigma.append(float(np.linalg.svd(jacobian, compute_uv=False)[-1]))
                retried.append(bool(guard.last.get('retried', False)))
                rejected.append(bool(guard.last.get('rejected', False)))
                previous_row, previous = i, q
            name = 'candidate' if guarded else 'baseline'
            positions = np.asarray(positions)
            outputs[name] = positions
            mode_stats[name] = dict(
                max_step_deg=float(np.degrees(steps).max()),
                steps_above_3deg=int(np.sum(np.asarray(steps) > C.DEFAULT_MAX_JOINT_STEP_RAD + 1e-7)),
                position_error_mm_p50_p95_max=percentiles(errors),
                rotation_error_deg_p50_p95_max=percentiles(angles),
                retries=int(sum(retried)), rejections=int(sum(rejected)), solver_failures=raw_failures,
                nonfinite=int(np.sum(~np.isfinite(positions))),
                bounds_violations=int(np.sum(np.any((positions < C.ARM_LOWER - 1e-7)
                                                    | (positions > C.ARM_UPPER + 1e-7), axis=1))),
                runtime_ms_p50_p95_max=percentiles(times))
            arrays[f'{mode}_{name}'] = positions
            arrays[f'{mode}_{name}_error_mm'] = np.asarray(errors)
            arrays[f'{mode}_{name}_rotation_error_deg'] = np.asarray(angles)
            arrays[f'{mode}_{name}_retried'] = np.asarray(retried)
            arrays[f'{mode}_{name}_rejected'] = np.asarray(rejected)
            arrays[f'{mode}_{name}_sigma_min'] = np.asarray(sigma)
        if not sequential:
            normal = ~arrays[f'{mode}_candidate_retried'] & ~arrays[f'{mode}_candidate_rejected']
            mode_stats['normal_solve_rows'] = int(normal.sum())
            mode_stats['normal_solve_max_difference_deg'] = float(np.degrees(
                abs(outputs['candidate'][normal] - outputs['baseline'][normal])).max()) if normal.any() else 0.
            delta = (arrays[f'{mode}_candidate_error_mm'] - arrays[f'{mode}_baseline_error_mm'])
            mode_stats['position_error_increase_mm_p50_p95_max'] = percentiles(delta)
            mode_stats['baseline_vs_recorded_max_difference_deg'] = float(np.degrees(
                abs(outputs['baseline'] - recorded[rows])).max())
        results[mode] = mode_stats
    event = int(np.argmin(abs(t[rows] - 96.437)))
    results['event_96p437'] = dict(
        time_s=float(t[rows[event]]),
        recorded_delta_deg=np.degrees(recorded[rows[event]] - recorded[rows[event] - 1]).tolist(),
        baseline_delta_deg=np.degrees(arrays['matched_seed_baseline'][event] - recorded[rows[event] - 1]).tolist(),
        candidate_delta_deg=np.degrees(arrays['matched_seed_candidate'][event] - recorded[rows[event] - 1]).tolist(),
        position_error_mm={n: float(arrays[f'matched_seed_{n}_error_mm'][event])
                           for n in ('baseline', 'candidate')})
    checks = dict(
        normal_solves_unchanged=results['matched_seed']['normal_solve_max_difference_deg'] < 1e-6,
        matched_steps_bounded=results['matched_seed']['candidate']['steps_above_3deg'] == 0,
        sequential_steps_bounded=results['sequential']['candidate']['steps_above_3deg'] == 0,
        finite=all(results[m]['candidate']['nonfinite'] == 0 for m in ('matched_seed', 'sequential')),
        joint_bounds=all(results[m]['candidate']['bounds_violations'] == 0 for m in ('matched_seed', 'sequential')))
    report = dict(source=str(args.episode), rows=int(len(rows)), comparisons=results,
                  checks=checks, command_guard_passed=all(checks.values()), hardware_validated=False,
                  urdf_sha256=hashlib.sha256(Path(C.DEFAULT_REAL_URDF_PATH).read_bytes()).hexdigest(),
                  limitations=[
                      'Only recorded valid continuous-follow TCP goals are used; no raw Pico packet or original IK-thread schedule is available.',
                      'Matched-seed isolates the command-law change. Sequential replay evolves candidate IK state at recorded state cadence.',
                      'Bounding IK steps can increase task error and latency; this is not proof of corrected physical tracking or sag.',
                      'No robot, camera or Pico service was accessed.'])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'ik_replay.json').write_text(json.dumps(report, indent=2) + '\n')
    np.savez_compressed(args.output / 'ik_replay_arrays.npz', **arrays)
    print(json.dumps(report, indent=2))
    return int(not report['command_guard_passed'])


if __name__ == '__main__':
    raise SystemExit(main())
