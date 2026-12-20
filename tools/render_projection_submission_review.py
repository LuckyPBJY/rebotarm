#!/usr/bin/env python3
"""Publish a local offline assessment, including failures and power-off state."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--regression-log',type=Path,required=True)
    ap.add_argument('--switch-log',type=Path,required=True)
    args=ap.parse_args();root=args.directory
    stress=json.loads((root/'projection_uncertainty_stress/review.json').read_text())
    arrays=np.load(root/'projection_uncertainty_stress/arrays.npz',allow_pickle=False)
    center=json.loads((root/'j2_equilibrium_center/review.json').read_text())
    match=re.search(r'Offline checks: (\d+)/(\d+) passed',args.regression_log.read_text())
    if not match:raise ValueError('Regression must be complete')
    switch_text=args.switch_log.read_text()
    switch_ok='Ran 10 tests' in switch_text and switch_text.rstrip().endswith('OK')
    if not switch_ok:raise ValueError('Switch failure check must complete')
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    for case,color in zip(center['results'],('tab:blue','tab:orange')):
        pairs=case['pairs'];axes[0].scatter([p['nominal_gravity_nm'] for p in pairs],
            [p['even_residual_nm'] for p in pairs],s=22,alpha=.7,label=case['partition'],color=color)
    data=np.array([p['nominal_gravity_nm'] for case in center['results'] for p in case['pairs']])
    x=np.linspace(min(data),max(data),100);p=center['parameters']
    axes[0].plot(x,p[0]*x+p[1],color='black',label='Effective center fit on slow legs')
    axes[0].axhline(0.,color='grey',ls='--',label='Nominal support correction')
    axes[0].set(xlabel='Nominal J2 gravity (Nm)',ylabel='Conditional even residual (Nm)',title='Independent faster-leg assessment')
    floors=(.3,.6,.9);ticks=np.arange(len(floors))
    for offset,policy,label,color in ((-.18,'original','Original','grey'),(.18,'projection_with_interval_gate','Friction retirement only','tab:orange')):
        values=[max(c['maximum_uncommanded_drift_deg'] for c in stress['results'] if c['policy']==policy and not c['out_of_interval'] and c['kinetic_friction']==floor) for floor in floors]
        axes[1].bar(ticks+offset,values,width=.36,label=label,color=color)
    axes[1].axhline(.1,color='red',ls='--',label='Declared 0.1 deg acceptance')
    axes[1].set(xticks=ticks,xticklabels=[str(f) for f in floors],xlabel='Synthetic kinetic friction (Nm)',
        ylabel='Worst uncommanded drift (deg)',title='3 / 27 projection cases still fail')
    for index,case in enumerate(stress['results']):
        if not case['out_of_interval']:continue
        axes[2].plot(arrays['t'],np.degrees(arrays['q'][:,index]),label=case['policy'])
    axes[2].set(xlabel='Synthetic time (s)',ylabel='Uncommanded joint motion (deg)',title='Wrong interval is a dangerous negative control')
    for axis in axes:axis.grid(alpha=.25);axis.legend(fontsize=7)
    fig.suptitle('OFFLINE ASSESSMENT: NOT READY FOR HARDWARE; robot powered off by operator')
    fig.tight_layout(rect=(0,0,1,.92))
    folder=root/'submission_recovery_review';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'assessment.png',dpi=150);plt.close(fig)
    package=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'
    cleanup=package/'logs/j3_kinetic_trial_20261109_081104/operator_poweroff_cleanup.json'
    files=[Path(__file__),args.regression_log,args.switch_log,root/'projection_uncertainty_stress/review.json',
        root/'j2_equilibrium_center/review.json',cleanup,
        package/'rebot_b601_teleop/mit_delivery.py',package/'rebot_b601_teleop/offline_support_projection.py',
        package/'rebot_b601_teleop/joint_probe_owner.py',package/'rebot_b601_teleop/recoverable_probe_owner.py',
        package/'rebot_b601_teleop/j3_local_trial.py',package/'scripts/run_joint_identification.py',
        package/'scripts/check_support_projection_submission.py',package/'scripts/check_probe_release.py',
        Path(__file__).with_name('switch_prepared_probe_owner.py')]
    held=center['results'][1]
    output=dict(verdict='NOT_READY_FOR_HARDWARE',physical_solution_validated=False,
        latest_user_constraint='Offline assessment only; user powered robot off.',
        robot_power_off_source='User statement; no bus queried after power-off.',
        old_owner_process_stopped=True,new_real_motion_commands_issued=False,
        software_regression=dict(passed=int(match[1]),total=int(match[2]),extra_switch_failure_checks=10),
        submission_recovery='Per-axis SDK-accepted carried-friction snapshot restored together with accepted support; unknown carry is never invented.',
        release_failure='Explicit release preempts feedback. Failed disable is terminal with unknown enable state and no further MIT sends; transition refuses to connect or enable a new owner.',
        conditional_stress=dict(cases=stress['within_interval_projection_cases'],failures=stress['within_interval_projection_drift_failures'],
            negative_control_is_not_a_physical_trial=True),
        J2_effective_center_fit=dict(held_out_fast_force_error_nm_p50_p95=held['force_error_nm_p50_p95'],
            old_force_error_nm_p50_p95=held['old_constant_model_force_error_nm_p50_p95'],
            hold_center_correction_nm=center['predicted_J2_hold_center_correction_nm'],
            model_parameters_installed_on_hardware=False),
        reason_not_ready='Friction retirement improves the tested imbalance but does not eliminate all drift. Incorrect load bounds can introduce new motion. Joint load-center/support/friction behavior remains physically unproven.',
        next_offline_work='Evaluate the load-center correction and friction decomposition as one control law; retain all existing counterexamples and reject unqualified intervals.',
        source_sha256={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in files})
    (folder/'assessment.json').write_text(json.dumps(output,indent=2)+'\n')
    lines=['离线评测结论：当前方案不具备直接上机条件，尚未根治。','',
        f'软件回归 {match[1]}/{match[2]} 通过；切换失败检查额外重跑 10 项通过。',
        '已修复：失败关节的摩擦分量与最后已提交支撑偏置同步恢复；未知分量不当成可撤摩擦。',
        '已修复：卸力优先处理；失能提交失败时明确报告电机状态未知，停止后续 MIT 写入；禁止自动接管使能。','',
        f"保持压力评测：27 组条件模型中，单独撤摩擦仍有 {stress['within_interval_projection_drift_failures']} 组超过 0.1° 漂移门槛。",
        '故意错误标定的反例会产生额外漂移，说明负载区间不能绕过资格验证。',
        f"J2 支撑中心拟合：慢速段训练、快速段验证，力矩误差 P50 从 {held['old_constant_model_force_error_nm_p50_p95'][0]:.3f} 降到 {held['force_error_nm_p50_p95'][0]:.3f} N·m。",
        '这支持先修正支撑中心，再处理残留摩擦；尚不等于完整闭环或全工作区物理验证。','',
        '下一步仅离线验证联合控制方案，继续保留目前发现的反例，不修改门槛来制造通过。',
        '真机由用户手动关闭；旧控制 PID 415755 已退出。软件卸力提交没有确认成功，不能将手动断电记成软件卸力成功。',
        '本轮卸力请求之后没有重新打开总线，没有使能或执行新动作。']
    (folder/'assessment.txt').write_text('\n'.join(lines)+'\n')
    (root/'latest_offline_review.json').write_text(json.dumps(dict(path=str((folder/'assessment.json').resolve()),verdict=output['verdict'],robot_powered_off_by_operator=True),indent=2)+'\n')
    print(json.dumps(dict(verdict=output['verdict'],software_regression=output['software_regression'],conditional_stress=output['conditional_stress'])))


if __name__=='__main__':main()
