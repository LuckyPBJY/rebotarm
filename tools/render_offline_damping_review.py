#!/usr/bin/env python3
"""Build an offline review from frozen results; never imports a motor interface."""
import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--stress', type=Path, required=True)
    parser.add_argument('--dry-manifest', type=Path, required=True)
    parser.add_argument('--regression-log', type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    physical = json.loads((directory / 'validation.json').read_text())
    stress = json.loads(args.stress.read_text())
    dry = json.loads(args.dry_manifest.read_text())
    regression = args.regression_log.read_text()
    match = re.search(r'Offline checks: (\d+)/(\d+) passed', regression)
    if not match:
        raise ValueError('A completed regression summary is required')
    rows = physical['results']
    if not rows:
        raise ValueError('No actual-trajectory reproduction results')
    arrays = np.load(directory / 'validation_arrays.npz', allow_pickle=False)
    for row in rows:
        for name, expected in row['frozen_inputs_sha256'].items():
            value = arrays[row['frozen_inputs_prefix'] + '_' + name]
            if hashlib.sha256(value.tobytes()).hexdigest() != expected:
                raise ValueError('Frozen input changed: ' + name)

    fig, axes = plt.subplots(len(rows), 2, figsize=(15, 3 * len(rows)), squeeze=False)
    for index, row in enumerate(rows):
        key = row['frozen_inputs_prefix']
        t = arrays[key + '_t']
        q = arrays[key + '_measured_q']
        pred_q = arrays[key + '_predicted_q']
        v = arrays[key + '_measured_v']
        pred_v = arrays[key + '_predicted_v']
        label = f"{row['profile']} / run {row['run']}"
        left, right = axes[index]
        left.plot(t, np.degrees(q - q[0]), label='Recorded native position', lw=1)
        left.plot(t, np.degrees(pred_q - q[0]), label='Model; same recorded MIT commands', lw=1)
        left.set_ylabel('J3 displacement (deg)')
        left.set_title(f"{label}: position P95 error {row['position_error_deg_p95']:.2f} deg")
        right.plot(t, v, label='Recorded native velocity', lw=.9)
        right.plot(t, pred_v, label='Model velocity', lw=.9)
        for limit in (-.2, .2):
            right.axhline(limit, color='red', ls='--', lw=.8)
        right.set_ylabel('J3 velocity (rad/s)')
        right.set_title(f"Moving velocity RMS error {row['moving_velocity_rms_rad_s']:.3f} rad/s")
        for axis in (left, right):
            axis.set_xlabel('Time since run start (s)')
            axis.grid(alpha=.25)
            axis.legend(loc='best', fontsize=8)
    fig.suptitle('OFFLINE MODEL FIDELITY: FAILED\nRecorded states unchanged; candidate damping was not applied to hardware')
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.savefig(directory / 'validation.png', dpi=150)
    plt.close(fig)

    candidate_results = []
    for gain in (2., 5.):
        cases = [r for r in stress['candidate_comparisons'] if r['additional_damping'] == gain]
        if len(cases) != 18:
            raise ValueError('Incomplete damping sensitivity cases')
        candidate_results.append(dict(extra_gain=gain, cases=len(cases),
            maximum_predicted_speed_rad_s=max(r['actual_peak_speed_rad_s'] for r in cases),
            maximum_predicted_tracking_error_deg=max(r['maximum_reference_error_deg'] for r in cases),
            simulated_guard_rows=sum(r['guard_rows'] for r in cases),
            physical_validation_passed=False))
    passed = sum(r['strict_reproduction_passed'] for r in rows)
    missed = sum(r['model_missed_actual_speed_stop'] for r in rows)
    sources = [directory / 'validation.json', directory / 'validation_arrays.npz',
        args.stress, args.dry_manifest, args.regression_log, Path(__file__)]
    review = dict(created_utc=datetime.now(timezone.utc).isoformat(),
        verdict='REJECT_AS_VALIDATED_PHYSICAL_FIX',
        reason='The model misses actual velocity transients and real speed-guard stops.',
        new_hardware_commands_issued=False, physical_parameters_changed=False,
        measured_states_interpolated_or_replaced=False,
        physical_reproduction=dict(passed=passed, total=len(rows),
            missed_actual_speed_guard_stops=missed, results=rows),
        conditional_damping_sensitivity=candidate_results,
        sensitivity_is_not_physical_proof=True,
        regression=dict(passed=int(match[1]), total=int(match[2]),
            all_passed=match[1] == match[2]),
        dry_run=dict(execute=dry['execute'],
            profile=dry['experiment_profile']['initial_profile'],
            live_trial_allowed=dry['experiment_profile']['live_trial_allowed']),
        next_step='Use the frozen existing data to revise and independently validate velocity dynamics before selecting new physical parameters.',
        limitations=physical['limitations'],
        source_sha256={str(p.resolve()):digest(p) for p in sources})
    (directory / 'review.json').write_text(json.dumps(review, indent=2, ensure_ascii=False) + '\n')
    lines = [
        '离线验证结论：目前方案未通过物理效果验证，不作为已修复方案上机。',
        '',
        '方法：在各次实测姿态下，输入原始录制的 MIT 指令，比较模型预测与原始电机反馈。',
        '未插值、替换实测状态；本次验证未发送新真机指令或修改真机参数。',
        '',
        f'实测轨迹复现：{passed}/{len(rows)} 通过；漏报 {missed} 次实际超速保护。',
        '各次 J3 实测 / 模型速度峰值（rad/s）：',
    ]
    for row in rows:
        lines.append(f"  {row['profile']} run {row['run']}: {row['measured_peak_speed_rad_s']:.4f} / {row['predicted_peak_speed_rad_s']:.4f}")
    lines.extend(['',
        '额外阻尼 2、5 的模型敏感性计算共 36 组，均未触及模拟保护阈值。',
        '但模型本身未通过实测复现，因此这些结果不能证明真机有效，也不能证明延迟闭环稳定。',
        f"软件离线回归：{match[1]}/{match[2]} 组检查通过。软件检查通过不等于物理效果通过。",
        f"候选参数 dry-run：execute={dry['execute']}，live_trial_allowed={dry['experiment_profile']['live_trial_allowed']}。",
        '',
        '下一步：使用已冻结的现有数据修正速度动态模型，再用独立实测片段验收；当前不继续盲调参数。',
        '限制：局部单轴模型、其余关节视为固定，未独立辨识电流环和实际传输/执行延迟；不代表全姿态遥操作已解决。',
        '完整数值与来源哈希见 review.json；曲线见 validation.png。',
    ])
    (directory / 'review.txt').write_text('\n'.join(lines) + '\n')
    print(json.dumps({k:review[k] for k in ('verdict','regression','dry_run')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
