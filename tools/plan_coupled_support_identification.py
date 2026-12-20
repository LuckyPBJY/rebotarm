#!/usr/bin/env python3
"""Offline information-based J2/J3 support experiment design, never executable.

Select original historical poses by physical gravity features, not joint-angle
distance or repeated samples. Check local target paths against the URDF only.
No device interface, physical outcome prediction or automatic relocation.
"""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import h5py
import numpy as np
import pinocchio as pin

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'xr_teleop/rebot_b601_teleop'
sys.path[:0] = [str(PACKAGE), str(PACKAGE / 'scripts')]
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_model import gravity_regressor
from rebot_b601_teleop.joint_identification import ProbeSettings, make_legs, cruise
from plan_static_identification import build_geometry, inspect_path


def svd_summary(matrix, threshold):
    singular = np.linalg.svd(matrix, compute_uv=False)
    selected = singular[singular > threshold]
    return dict(formal_rank=len(selected), singular_values=singular.tolist(),
                retained_condition_number=float(selected[0] / selected[-1]) if len(selected) else None,
                rank_threshold=threshold)


def select_training(features, count, excluded):
    """Greedy regularized log-determinant design in a declared whitened basis."""
    information = np.eye(features.shape[-1]) * 1e-6
    chosen = []
    for _ in range(count):
        remaining = [i for i in range(len(features)) if i not in chosen and i not in excluded]
        if not remaining:
            raise ValueError('Insufficient distinct historical poses for the declared design')
        scores = [np.linalg.slogdet(information + features[i].T @ features[i])[1] for i in remaining]
        selected = remaining[int(np.argmax(scores))]
        chosen.append(selected)
        information += features[selected].T @ features[selected]
    return chosen


def force_error_amplification(features, selected):
    matrix = features[selected].reshape(-1, features.shape[-1])
    weights = features @ np.linalg.pinv(matrix, rcond=1e-9)
    # Induced L-infinity gain: a conditional bound for a linear force model
    # when every training response error is independently within +/-epsilon.
    # This is a deterministic sensitivity, not a claim about actual errors.
    return np.sum(abs(weights), axis=-1)


def exchange_for_force_prediction(features, selected, excluded):
    selected = list(selected)
    before = force_error_amplification(features, selected)
    history = [float(before.max())]
    for _ in range(20):
        best = (history[-1], None)
        remaining = [i for i in range(len(features)) if i not in selected and i not in excluded]
        for slot in range(len(selected)):
            for candidate in remaining:
                proposal = selected.copy()
                proposal[slot] = candidate
                matrix = features[proposal].reshape(-1, features.shape[-1])
                if np.linalg.matrix_rank(matrix, tol=1e-8) < features.shape[-1]:
                    continue
                gain = float(force_error_amplification(features, proposal).max())
                if gain < best[0] - 1e-8:
                    best = (gain, proposal)
        if best[1] is None:
            break
        selected = best[1]
        history.append(best[0])
    return selected, before, force_error_amplification(features, selected), history


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--training-poses', type=int, default=6)
    args = ap.parse_args()
    if args.training_poses < 5:
        ap.error('At least five training poses are required for the declared gravity/offset design')
    args.output.mkdir(parents=True, exist_ok=True)
    coverage_path = args.directory / 'cross_pose_hold_review/review.json'
    coverage = json.loads(coverage_path.read_text())
    model, geometry = build_geometry()
    data = model.createData()
    urdf = Path(C.DEFAULT_REAL_URDF_PATH)
    settings = ProbeSettings()
    with h5py.File(coverage['episode'], 'r') as f:
        if hashlib.sha256(urdf.read_bytes()).hexdigest() != f.attrs['urdf_sha256']:
            raise ValueError('Historical/current real URDF mismatch')
        raw_q = f['streams/state/feedback_acquisition/raw_position'][:]
        raw_read_ns = f['streams/state/feedback_acquisition/read_end_ns'][:]
        episode_start_ns = int(f.attrs['start_mono_ns'])
    parameter_scale = np.array([[inertia.mass] + [inertia.mass * .1] * 3
                                for inertia in list(model.inertias)[1:]]).reshape(-1)

    def features(q):
        # Dimensionless coefficient perturbations: one nominal link mass or
        # a first-moment perturbation of mass*0.1m. These are design units,
        # never measured parameter bounds or a safety certificate.
        return gravity_regressor(model, data, np.r_[q, 0., 0.])[1:4] * parameter_scale

    candidates, rejected = [], []
    for plateau in coverage['plateaus']:
        if plateau['duration_s'] < 1.5:
            continue
        index = plateau['representative_original_row']
        center = np.array(plateau['representative_q_rad'])
        np.testing.assert_array_equal(center, raw_q[index, :6])
        if any(np.max(abs(center - np.array(item['center_rad']))) < np.radians(1.) for item in candidates):
            continue
        try:
            legs = make_legs(center, settings)
        except ValueError as exc:
            rejected.append(dict(original_row=index, reason=str(exc)))
            continue
        # Four coupled diagonals are an additional validation target, not a
        # change to the one-axis owner or a live motion/amplitude policy.
        coupled = []
        for sign2, sign3 in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            endpoint = center.copy()
            endpoint[1:3] += np.radians(3.) * np.array([sign2, sign3])
            coupled.extend([endpoint, center.copy()])
        path = [center] + [leg.end for leg in legs] + coupled
        check = inspect_path(path, model, geometry, C.gripper_motor_rad_to_travel(raw_q[index, 6]))
        if check['issues']:
            rejected.append(dict(original_row=index, reason='local_URDF_geometry', issues=check['issues'][:5]))
            continue
        gravity = pin.computeGeneralizedGravity(model, data, np.r_[center, 0., 0.])[:6].copy()
        feature = features(center)
        candidates.append(dict(
            original_row=index, source_time_s=float((int(raw_read_ns[index]) - episode_start_ns) * 1e-9),
            center_rad=center.tolist(), center_deg=np.degrees(center).tolist(),
            raw_gripper_motor_rad=float(raw_q[index, 6]),
            nominal_gravity_nm=gravity.tolist(), minimum_local_tcp_z_m=check['minimum_tcp_z_m'],
            local_geometry=check,
            target_legs=[dict(joint=leg.joint + 1, speed_rad_s=leg.speed_rad_s,
                              begin_rad=leg.begin.tolist(), end_rad=leg.end.tolist(),
                              label=leg.label, target_duration_s=cruise(leg, 0., settings)[4]) for leg in legs],
            coupled_validation_targets_rad=[q.tolist() for q in coupled],
            feature=feature,
        ))
    if len(candidates) < args.training_poses + 2:
        raise ValueError('Insufficient original historical poses for training and two held-out poses')
    x_gravity = np.array([c['feature'] for c in candidates])
    # Include per-axis torque offsets as nuisance parameters; otherwise the
    # optimizer can disguise drive bias as a uniquely identified mass change.
    x = np.array([np.c_[value, .5 * np.eye(3)] for value in x_gravity])
    _, singular, vh = np.linalg.svd(x.reshape(-1, x.shape[-1]), full_matrices=False)
    threshold = singular[0] * 1e-9
    rank = int(np.sum(singular > threshold))
    basis = vh[:rank].T
    whitened = x @ (basis / (singular[:rank] / np.sqrt(len(candidates))))
    # Reserve poses using only geometry and nominal features, never measured
    # force responses. They remain disjoint from subsequent force fitting.
    order = np.argsort([c['nominal_gravity_nm'][1] for c in candidates])
    held_out = [int(order[len(order) // 3]), int(order[2 * len(order) // 3])]
    training = select_training(whitened, args.training_poses, held_out)
    initial_design_rank = svd_summary(x[training].reshape(-1, x.shape[-1]), threshold)['formal_rank']
    # A fixed number of poses is not success: add an informative pose until
    # all candidate-pool directions are covered, never lower the rank gate.
    while svd_summary(x[training].reshape(-1, x.shape[-1]), threshold)['formal_rank'] < rank:
        if len(training) >= len(candidates) - len(held_out):
            raise ValueError('Held-out split prevents full observable coverage; redesign the split')
        training = select_training(whitened, len(training) + 1, held_out)
    information_selected = list(training)
    training, gain_before, gain_after, exchange_history = exchange_for_force_prediction(
        whitened, training, held_out)
    calibration_path = args.directory / 'j2_paired_load_inputs.npz'
    old_q = np.unique(np.load(calibration_path, allow_pickle=False)['q'], axis=0)
    old_gravity = np.array([features(q) for q in old_q])
    old_full = np.array([np.c_[value, .5 * np.eye(3)] for value in old_gravity])
    gravity_singular = np.linalg.svd(x_gravity.reshape(-1, x_gravity.shape[-1]), compute_uv=False)
    old_only_j2 = old_gravity[:, 0, :]
    # An exact yaw-invariance check prevents treating every geometrically
    # distant pose as a physically new gravity configuration.
    probe = np.array(candidates[0]['center_rad'])
    yaw = probe.copy()
    yaw[0] += .5
    yaw_difference = float(np.max(abs(features(probe) - features(yaw))))
    if yaw_difference > 1e-10:
        raise ValueError('Vertical base-yaw gravity-feature invariance unexpectedly failed')
    selected_training = x[training].reshape(-1, x.shape[-1])
    reference_rank = svd_summary(x.reshape(-1, x.shape[-1]), threshold)
    training_rank = svd_summary(selected_training, threshold)
    train_projection = np.linalg.pinv(selected_training, rcond=1e-9) @ selected_training
    validation_projection_error = [float(np.linalg.norm(x[i] @ (np.eye(x.shape[-1]) - train_projection)))
                                   for i in held_out]
    for index, candidate in enumerate(candidates):
        candidate.pop('feature')
        candidate['partition'] = ('training' if index in training else
                                  'held_out_pose' if index in held_out else 'reserve')
    block_duration = settings.baseline_s + sum(leg['target_duration_s'] + settings.dwell_s
                                              for leg in candidates[0]['target_legs'])
    # Two repeats per held-out pose permit independent history checks. A single
    # long hold is needed to screen the observed delayed drift; its exact
    # earlier onset is not promoted to a guaranteed maximum release time.
    minimum_hold_s = 1800.
    sources = [Path(__file__), coverage_path, calibration_path, urdf,
               PACKAGE / 'rebot_b601_teleop/gravity_model.py',
               PACKAGE / 'rebot_b601_teleop/joint_identification.py',
               PACKAGE / 'scripts/plan_static_identification.py',
               PACKAGE / 'rebot_b601_teleop/config.py']
    report = dict(
        schema='offline_coupled_support_design_v1', hardware_accessed=False,
        ready_for_live_motion=False, executable_route=False,
        source_episode=coverage['episode'], raw_observations_modified=False,
        settings=asdict(settings), candidates=candidates, rejected_candidates=rejected,
        selected_training_candidate_indices=training, held_out_candidate_indices=held_out,
        selection_method=dict(initial='greedy log determinant on whitened physical gravity plus offset features',
                              refinement='local pose exchange minimizing worst force-response L-infinity error gain',
                              information_selected_indices=information_selected,
                              before_maximum_gain_by_joint=gain_before.max(axis=0).tolist(),
                              after_maximum_gain_by_joint=gain_after.max(axis=0).tolist(),
                              held_out_gain_by_joint=gain_after[held_out].tolist(),
                              maximum_gain_exchange_history=exchange_history,
                              conditional_linear_model_only=True,
                              training_response_error_bound_physically_qualified=False),
        observable_design=dict(
            requested_minimum_training_poses=args.training_poses,
            initial_training_design_formal_rank=initial_design_rank,
            extra_training_poses_required_for_rank=len(training) - args.training_poses,
            torque_axes=['J2', 'J3', 'J4'], parameter_scale=parameter_scale.tolist(),
            torque_offset_design_unit_nm=.5, first_moment_design_length_m=.1,
            gravity_only_pool=svd_summary(x_gravity.reshape(-1, x_gravity.shape[-1]), gravity_singular[0] * 1e-9),
            gravity_only_old_local_sweep=svd_summary(old_gravity.reshape(-1, old_gravity.shape[-1]), gravity_singular[0] * 1e-9),
            gravity_only_old_actual_J2_force_rows=svd_summary(old_only_j2, gravity_singular[0] * 1e-9),
            gravity_plus_offsets_pool=reference_rank,
            gravity_plus_offsets_training=training_rank,
            gravity_plus_offsets_old_local_sweep=svd_summary(old_full.reshape(-1, old_full.shape[-1]), threshold),
            held_out_feature_outside_training_rowspan_norm=validation_projection_error,
            base_yaw_only_feature_maximum_difference=yaw_difference,
            all_pool_observable_directions_in_training=training_rank['formal_rank'] == rank,
            design_rank_is_not_statistical_or_physical_validation=True,
            old_sweep_unique_native_poses=len(old_q),
            old_sweep_rows_are_correlated_not_independent_trials=True,
        ),
        required_records=[
            'Original seven-axis native p/v/tau, motor status, MOS/rotor temperatures and all sequence/time bounds.',
            'Actual SDK accepted payload per joint, encoded MIT fields, submission times and per-axis delivery results.',
            'Reference/target, gravity, load residual, direction-friction state, all extra feedback torque and saturation.',
            'Contact/payload configuration and external-clearance evidence, without modifying or interpolating observations.',
        ],
        analysis_protocol=[
            'Pair opposite directions at matched whole-arm pose and speed; use time-window momentum balance to bound dynamic contamination.',
            'Fit only the selected training poses. Estimate observable gravity combinations plus torque offsets; do not claim all link masses/COMs are uniquely identified.',
            'Fit odd friction versus load and speed separately; repeat visits to test history asymmetry and record temperature.',
            'Keep two pose-disjoint validation blocks, their repeats and coupled J2/J3 diagonals out of force fitting.',
            'Do not absorb physical torque-offset/encoding residual into a friction floor; reject missing or insufficient error budgets.',
            'A fixed-duration hold is only a drift screen; it cannot certify indefinite holding or an unvisited workspace.',
        ],
        timing=dict(one_paired_probe_block_target_plus_dwell_s=block_duration,
                    training_block_count=len(training), held_out_block_count_with_repeat=2 * len(held_out),
                    planned_block_time_without_relocation_or_settling_s=block_duration * (len(training) + 2 * len(held_out)),
                    delayed_drift_screen_hold_s=minimum_hold_s,
                    long_hold_pose_selection='greatest validated J2/J3 gravity lever arm after initial short tests',
                    note='Includes a 30-minute drift screen because a prior no-contact event appeared after about28minutes; do not hide this cost or call a short trial long-term validation.'),
        limitations=[
            'Historical native poses are proposals, never a current live start or a safe route between poses.',
            'Geometry covers discretely sampled nonadjacent self collision and joint bounds only; table, cables, payload and external objects are not modeled.',
            'Low TCP poses remain explicit proposals requiring external geometry review, not silently omitted from the full objective.',
            'The design uses nominal physical features. Actual realized excitations and independent force residuals must be audited before fitting/acceptance.',
            'Formal rank can be inflated by tiny quantized posture changes; singular values are retained and practical uncertainty must be checked.',
            'Symmetric direction pairing does not prove true gravity when friction asymmetry or unknown contact is present.',
        ],
        source_sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    )
    np.savez_compressed(args.output / 'design_arrays.npz',
                        candidate_gravity_features=x_gravity, candidate_with_offsets=x,
                        observable_basis=basis, whitened_features=whitened,
                        old_native_q=old_q, old_gravity_features=old_gravity)
    report['source_sha256'][str((args.output / 'design_arrays.npz').resolve())] = hashlib.sha256((args.output / 'design_arrays.npz').read_bytes()).hexdigest()
    (args.output / 'design.json').write_text(json.dumps(report, indent=2) + '\n')
    snapshot = args.output / 'source'
    snapshot.mkdir(exist_ok=True)
    shutil.copyfile(Path(__file__), snapshot / Path(__file__).name)
    (args.output / 'assessment.txt').write_text(
        '离线辨识设计：仅为姿态与记录方案，不可自动执行。\n\n'
        f"历史候选{len(candidates)}个；训练{len(training)}个，独立留出{len(held_out)}个，每个留出姿态重复一次。\n"
        f"负载重力特征的形式秩：原局部扫动{report['observable_design']['gravity_only_old_local_sweep']['formal_rank']}，候选池{report['observable_design']['gravity_only_pool']['formal_rank']}。这里假设同时利用J2/J3/J4力矩；不等于原先只拟合J2时实际可辨识的参数数目。\n"
        f"计入力矩零偏后，训练设计覆盖{training_rank['formal_rank']}/{rank}个候选池可辨识方向。形式秩通过不代表实际噪声下参数可信。\n"
        f"进一步按力矩预测的最坏误差放大率换点，候选池最大放大率从{float(gain_before.max()):.2f}降至{float(gain_after.max()):.2f}。这是线性模型下的条件敏感度，不是实测误差界或稳定性证明。\n"
        '绕竖直底座轴单独转动不改变该重力特征，已做数值验证；整臂角度距离只能作局部几何筛查，不能代替力学覆盖分析。\n'
        f"成对探测目标及停留约{report['timing']['planned_block_time_without_relocation_or_settling_s']/60:.1f}分钟，另需至少30分钟延迟漂移筛查；均未包含换姿态、稳定等待和耦合运动时间。不能承诺几分钟验证长期持稳。\n"
        '训练、验证均需保留双向同姿态记录、温度、原始时间和实际编码下发值。验证姿态的力矩响应不得参与训练。\n'
        '真机仍关闭，未打开设备、使能或下发动作；未修改控制参数和仿真。\n')
    print(json.dumps(dict(candidates=len(candidates), rejected=len(rejected), training=training,
                         held_out=held_out, old_gravity_rank=report['observable_design']['gravity_only_old_local_sweep']['formal_rank'],
                         pool_gravity_rank=report['observable_design']['gravity_only_pool']['formal_rank'],
                         training_with_offsets_rank=training_rank['formal_rank'], required_rank=rank,
                         minimum_probe_minutes=report['timing']['planned_block_time_without_relocation_or_settling_s'] / 60.,
                         source_snapshot=str(snapshot))))


if __name__ == '__main__':
    main()
