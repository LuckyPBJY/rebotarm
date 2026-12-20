#!/usr/bin/env python3
"""Combine measured coverage and existing offline gates without promoting a model."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory', required=True, type=Path)
    args = ap.parse_args()
    root = args.directory
    folder = root / 'cross_pose_hold_review'
    coverage = json.loads((folder / 'review.json').read_text())
    actuator = json.loads((root / 'j2_actuator_margin/review.json').read_text())
    stress = json.loads((root / 'equilibrium_handoff_stress/review.json').read_text())
    reproduction = json.loads((root / 'validation.json').read_text())
    static = json.loads((root / 'static_hold_coverage/review.json').read_text())
    source_paths = [Path(__file__), Path(__file__).with_name('audit_cross_pose_hold.py'),
                    folder / 'review.json', folder / 'native_arrays.npz',
                    root / 'j2_actuator_margin/review.json',
                    root / 'equilibrium_handoff_stress/review.json', root / 'validation.json',
                    root / 'static_hold_coverage/review.json',
                    root / 'static_hold_coverage/regression_52.log']
    missing = []
    workspace = Path(__file__).resolve().parents[1]
    for session, episode, contact in (
        ('session_20261108_160827', 'ep_0000.h5', 'operator_reported_almost_no_external_contact'),
        ('session_20261108_051931', 'ep_0002.h5', 'operator_unsure_about_table_contact_near_250s'),
        ('session_20261108_035609', 'ep_0000.h5', 'contact_not_established'),
    ):
        path = workspace / 'datasets' / session / episode
        cache = workspace / 'xr_teleop/rebot_b601_teleop/logs' / (session + '_' + Path(episode).stem + '_quality') / 'analysis_arrays.npz'
        missing.append(dict(expected_original_path=str(path), original_available=path.exists(),
                            analysis_cache_available=cache.exists(), contact_context=contact,
                            used_for_physical_qualification=False))
    passed = sum(bool(item['strict_reproduction_passed']) for item in reproduction['results'])
    # Preserve the existing fixed reproduction gates. Do not reinterpret a
    # conditional static stress fixture as successful physical reproduction.
    assert not reproduction['all_physical_reproduction_cases_passed']
    report = dict(
        verdict='NOT_READY_FOR_HARDWARE', robot_powered_off_by_operator=True,
        hardware_commands_issued=False, runtime_profiles_modified=False,
        observed_states_modified=False, simulation_assets_modified=False,
        measured_cross_pose_coverage={k: coverage[k] for k in (
            'episode', 'raw_native_rows', 'stationary_evidence_rows', 'plateau_count',
            'plateau_total_duration_s', 'J2_calibration_near_rows', 'J2_calibration_near_plateaus',
            'nearest_calibration_distance_deg_p0_p50_p95', 'temperature_available')},
        same_pose_opposite_approach_pairs=len(coverage['opposite_approach_same_pose_pairs']),
        software_regression=static['software_regression'],
        conditional_static_fixture=dict(passed=stress['passed_cases'], total=stress['evaluated_cases'],
                                        physically_qualified=False),
        physical_reproduction=dict(passed=passed, total=len(reproduction['results']),
                                   all_passed=reproduction['all_physical_reproduction_cases_passed']),
        actuator_evidence=dict(remaining_assumed_margin_nm=actuator['candidate_remaining_static_margin_nm'],
                               observed_uncompensated_point_residual_max_nm=actuator['uncompensated_point_residual_max_nm'],
                               sufficient=False, worst_case_bound_certified=False),
        unavailable_originals=missing,
        decisions=[
            'Do not promote a local J2 load-center fit to a whole-workspace controller.',
            'Keep equilibrium handoff offline and disabled while holding/actuation bounds are unqualified.',
            'Do not retire carried friction on a fixed timer or infer sustained support from a previous directional torque.',
            'Do not use an unreproduced one-axis model to approve dynamic tracking gains.',
        ],
        next_acceptance_evidence=[
            'Separate pose-dependent load center and directional/history-dependent friction using opposite approaches at matched whole-arm poses.',
            'Reserve separate poses and repeats for validation; include extended-arm J2/J3 coupling rather than only a local J2 sweep.',
            'Include SDK encoding, submission provenance, quantized velocity, spring and damping forces in the torque budget; missing bounds deny handoff.',
            'Demonstrate stationary hold, start, reversal and resumed tracking without button-dependent torque scheduling.',
            'Require independent physical validation before claiming global stability; original data alone cannot prove a new closed-loop outcome.',
        ],
        source_sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
    )
    snapshot = folder / 'source'
    snapshot.mkdir(exist_ok=True)
    snapshots = {}
    for path in source_paths[:2]:
        destination = snapshot / path.name
        shutil.copyfile(path, destination)
        snapshots[str(path.resolve())] = str(destination.resolve())
    report['source_snapshots'] = snapshots
    (folder / 'assessment.json').write_text(json.dumps(report, indent=2) + '\n')
    lines = [
        '离线评测结论：当前方案未达到上机验收条件。真机保持关闭。', '',
        '1. 已通过的内容',
        f"软件回归 {static['software_regression']['passed']}/{static['software_regression']['total']} 通过。原型已修正各关节零速码判定，结合连续原始位置和时间确认停稳。",
        f"理想静态夹具 {stress['passed_cases']}/{stress['evaluated_cases']} 通过，但依赖未经真机认证的静摩擦下界和零执行误差假设，只说明算法在这些假设下成立。", '',
        '2. 本次新增的实测复核',
        f"最新 H5 共 {coverage['raw_native_rows']} 帧原始反馈，找到 {coverage['plateau_count']} 段停稳平台，合计 {coverage['plateau_total_duration_s']:.2f} 秒。",
        f"按整臂六关节最大差不超过0.15度判定，接近原 J2 拟合姿态的记录为 {coverage['J2_calibration_near_rows']} 帧；最近也相差 {coverage['nearest_calibration_distance_deg_p0_p50_p95'][0]:.2f} 度。",
        '这说明旧拟合没有覆盖这段遥操的姿态，不能把局部改善外推成全工作区改善。',
        f"同姿态、J2或J3反向接近的停稳平台配对为 {len(coverage['opposite_approach_same_pose_pairs'])} 组，H5无电机温度记录，无法据此认证稳定保持的力矩范围。",
        '三段旧录制在给定原路径已缺少H5，只剩分析缓存，本次未用缓存认证物理边界。', '',
        '3. 两项明确未通过',
        f"候选静态余量为 {actuator['candidate_remaining_static_margin_nm']:.5f} N·m；现有未补偿下发/反馈力矩关系的点残差最大 {actuator['uncompensated_point_residual_max_nm']:.5f} N·m，已超过余量。后者也不是认证后的最坏误差界。",
        f"原始命令驱动模型的物理轨迹复现 {passed}/{len(reproduction['results'])} 通过，仍不能用该模型批准新的动态增益或声称已消除突跳。", '',
        '4. 保留的修复方向及通过条件',
        '重力/有效负载中心与方向摩擦分开；运动中产生的摩擦项不能永久当作持稳负载。',
        '只有整臂停稳、姿态处于验证范围，且负载不确定性、执行误差、弹簧/阻尼等其余力矩都留有实测余量时，才允许切换持稳中心。条件不足则拒绝切换。',
        '下一轮验证必须在同一批有设计的轨迹中覆盖收拢、常用、伸臂姿态，以及J2/J3双向接近、停留、启动、反向、连续跟随；留出独立姿态和重复段评估，避免只反复采局部数据。',
        '这是一份待验证的设计要求，未生成自动执行动作，也未宣称所选姿态已通过碰撞检查。',
        '控制修复依据目标、实测状态和力矩证据，不使用跟随键决定补偿值，不插值改写状态，不增加遥操幅度限制。', '',
        '本轮只新增离线审查工具及结果；未改真机运行参数、标定或仿真资产，未打开设备、使能或发送电机命令。',
    ]
    (folder / 'assessment.txt').write_text('\n'.join(lines) + '\n')
    arrays = np.load(folder / 'native_arrays.npz', allow_pickle=False)
    t = (arrays['read_ns'] - arrays['read_ns'][0]) * 1e-9
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), gridspec_kw={'height_ratios': [2, 1]})
    actual = np.array(coverage['recorded_q_range_deg'])
    calibration = np.array(coverage['J2_calibration_q_range_deg'])
    for j in range(6):
        axes[0].plot([j + 1 - .1] * 2, actual[:, j], lw=8, color='tab:blue', alpha=.6)
        axes[0].plot([j + 1 + .1] * 2, calibration[:, j], lw=8, color='tab:orange', alpha=.9)
        axes[0].scatter([j + 1 + .1] * 2, calibration[:, j], color='tab:orange', s=25)
    axes[0].plot([], [], lw=8, color='tab:blue', label='Existing teleop native joint ranges')
    axes[0].plot([], [], lw=8, color='tab:orange', label='Local J2 identification ranges')
    axes[0].set(xticks=range(1, 7), xlabel='Joint', ylabel='Native position (deg)',
                title='Marginal ranges only; whole-arm pose proximity is checked separately')
    axes[0].legend()
    axes[1].plot(t, np.degrees(arrays['nearest_calibration_distance_rad']), lw=1)
    axes[1].axhline(.15, color='tab:orange', ls='--', label='0.15 deg geometric proximity threshold')
    # The review stores episode-relative time. Recover its exact offset from
    # the first native frame through the H5 metadata, without resampling.
    import h5py
    with h5py.File(coverage['episode'], 'r') as f:
        origin_offset = (int(arrays['read_ns'][0]) - int(f.attrs['start_mono_ns'])) * 1e-9
    for plateau in coverage['plateaus']:
        axes[1].axvspan(plateau['start_s'] - origin_offset,
                       plateau['end_s'] - origin_offset, color='tab:green', alpha=.13)
    axes[1].set(xlabel='Time from first native read (s)', ylabel='Nearest calibration pose\nmaximum joint difference (deg)',
                title='Green: original stationary plateaus; none enters the local calibration region')
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=.25)
    fig.suptitle('OFFLINE REVIEW: NOT READY FOR HARDWARE\nCoverage evidence does not certify physical stability')
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(folder / 'assessment.png', dpi=150)
    plt.close(fig)
    (root / 'latest_offline_review.json').write_text(json.dumps(dict(
        path=str((folder / 'assessment.json').resolve()), verdict=report['verdict'],
        robot_powered_off_by_operator=True), indent=2) + '\n')
    print(json.dumps(dict(verdict=report['verdict'], physical_reproduction=report['physical_reproduction'],
                         regression=report['software_regression'], assessment=str(folder / 'assessment.txt'))))


if __name__ == '__main__':
    main()
