#!/usr/bin/env python3
"""Render the offline friction/holding investigation with explicit limits."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--regression-log',type=Path,required=True)
    args=ap.parse_args();p=args.directory
    audit=json.loads((p/'paired_load_audit.json').read_text())
    fit=json.loads((p/'paired_load_friction_fit.json').read_text())
    hold=json.loads((p/'hold_drift_force_balance_review.json').read_text())
    events=json.loads((p/'powered_hold_native_events.json').read_text())
    models={name:json.loads((p/name/'full_rollout_fit.json').read_text()) for name in
        ('full_rollout_refit','friction_history_refit','load_friction_history_refit')}
    check=re.search(r'Offline checks: (\d+)/(\d+) passed',args.regression_log.read_text())
    if not check:raise ValueError('Wait for a completed offline regression')
    package=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'
    import sys
    sys.path.insert(0,str(package))
    from rebot_b601_teleop.offline_support_projection import BoundedSupportProjection
    bounds=hold['conditional_J2_even_odd_force_audit']['nominal_load_correction_nm_p10_p50_p90']
    low=np.zeros(6);high=np.zeros(6);low[1]=bounds[0];high[1]=bounds[2]
    projection=BoundedSupportProjection(low,high,axes=(1,))
    bias=np.zeros(6);bias[1]=hold['powered_hold']['holding_bias_start_end_nm'][0]
    carried=bias.copy();trace=[]
    for i in range(500):
        trace.append([i*.02,bias[1],carried[1]])
        result=projection.step(bias,carried,np.zeros(6),np.zeros(6),.02,interval_qualified=True)
        bias,carried=result.bias,result.carried
    trace=np.array(trace)
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    colors=('tab:blue','tab:orange','tab:green','tab:red')
    for i,case in enumerate(audit['results']):
        pairs=case['pair_details'];axes[0].scatter([r['nominal_load_magnitude_nm'] for r in pairs],
            [r['odd_residual_nm'] for r in pairs],s=20,alpha=.65,color=colors[i],
            label=case['capture']+(' train' if i<2 else ' held out'))
    x=np.linspace(4.,8.,100)
    axes[0].plot(x,fit['intercept_nm']+fit['load_coefficient']*x,color='black',label='Fit on captures 1/2')
    axes[0].axhline(fit['constant_baseline_nm'],ls='--',color='grey',label='Constant fit on captures 1/2')
    axes[0].set(xlabel='Nominal J3 gravity magnitude (Nm)',ylabel='Conditional odd force (Nm)',
        title='J3 load/friction relation improved')
    axes[0].legend(fontsize=8)
    first=hold['powered_hold']['first_motion_s_after_hold'];t0=int(events['start']['host_mono_ns'])
    movement=[r for r in events['events'] if r['feedback_complete']=='1']
    time=np.array([(int(r['host_mono_ns'])-t0)/1e9-first for r in movement])
    angle=np.degrees([float(r['raw_position2']) for r in movement])
    axes[1].scatter(time,angle,s=25,label='Selected original native samples')
    reference=hold['powered_hold']['reference_start_end_deg'][0]
    axes[1].axhline(reference,ls='--',color='red',label='Unchanged hold reference')
    axes[1].set(xlabel='Time from first observed drift (s)',ylabel='J2 angle (deg)',
        title=f"No-contact hold drift: {hold['powered_hold']['j2_drift_deg']:.2f} deg")
    axes[1].legend(fontsize=8)
    axes[2].axhline(trace[0,1],color='grey',ls='--',label='Original retained bias')
    axes[2].plot(trace[:,0],trace[:,1],label='Offline projection proposal')
    axes[2].fill_between(trace[:,0],bounds[0],bounds[2],alpha=.2,label='Conditional load interval (P10-P90)')
    axes[2].set(xlabel='Synthetic stationary-reference time (s)',ylabel='J2 residual bias (Nm)',
        title='Math prototype only; not hardware qualified')
    axes[2].legend(fontsize=8)
    for axis in axes:axis.grid(alpha=.25)
    fig.suptitle('OFFLINE INVESTIGATION: no new hardware motion; complete physical fix remains unproven')
    fig.tight_layout(rect=(0,0,1,.93));fig.savefig(p/'friction_and_hold_progress.png',dpi=150);plt.close(fig)
    module=package/'rebot_b601_teleop/offline_support_projection.py'
    source=[Path(__file__),module,args.regression_log,p/'paired_load_audit.json',p/'paired_load_friction_fit.json',
        p/'hold_drift_force_balance_review.json',p/'powered_hold_native_events.json']
    source += [p/name/'full_rollout_fit.json' for name in models]
    latest=fit['results'][-1]
    output=dict(hardware_commands_issued=False,physical_parameters_changed=False,
        physical_fix_validated=False,normal_teleop_projection_enabled=False,
        regression=dict(passed=int(check[1]),total=int(check[2])),
        J3_held_out_force_error_nm=dict(constant=latest['constant_error_p50_p95'],load_scaled=latest['load_model_error_p50_p95']),
        J2_no_contact_hold_drift=hold['powered_hold'],
        full_trajectory_model_assessments={name:dict(all_held_out_reproduction_passed=r['all_held_out_reproduction_passed'],results=r['results']) for name,r in models.items()},
        offline_projection=dict(production_integration=False,interval_independently_physically_qualified=False,
            test_condition='Synthetic stationary reference; conditional load interval assumed true.',
            starting_bias_nm=float(trace[0,1]),ending_bias_nm=float(trace[-1,1]),
            preserves_bias_minus_carried=True,
            warning='P10-P90 force-fit intervals are empirical summaries, not certified worst-case gravity bounds. Passing the mathematical contracts does not qualify hardware use.',
            offline_controller_fixture_checks=['Carried-friction and residual origins updated together; no support regrowth after resume.',
                'refresh=False recovery holds cannot retire support and reset stationarity evidence.',
                'Moving policy targets and unqualified intervals match the unmodified controller.'],
            remaining_integration=['Validate accepted SDK history across physical stop/resume and failed submissions.',
                'Validate complete controller/plant behavior with independently qualified calibration.',
                'Physically qualify load uncertainty and sustained hold across poses.']),
        source_sha256={str(path.resolve()):hashlib.sha256(path.read_bytes()).hexdigest() for path in source})
    (p/'progress_review.json').write_text(json.dumps(output,indent=2)+'\n')
    lines=['当前进展：找到负载相关摩擦与保持偏置的问题，离线原型已完成；尚未证明真机根治。','',
        f"1. J3：未参与拟合的最新片段，摩擦力矩误差 P50 从 {latest['constant_error_p50_p95'][0]:.3f} 降到 {latest['load_model_error_p50_p95'][0]:.3f} N·m。",
        '   这支持负载相关补偿；完整轨迹复现仍未通过，不能直接推广为全姿态物理模型。',
        f"2. J2：用户确认没有碰动，保持时自行偏移 {hold['powered_hold']['j2_drift_deg']:.3f}°，参考位置不变。",
        '   运动后携带的摩擦力被长期保留为保持偏置；其与真实负载误差不能仅靠方向可靠分开。',
        '   漂移前后电机力矩变化与位置弹簧、重力前馈变化一致；此处不是目标位置跳变。',
        '3. 离线原型：向负载不确定区间撤除显式携带的摩擦分量，同时保留 bias-carried 的负载分量。',
        '   不使用跟随按键，不修改目标位置、实测状态、Kp、Kd、速度或夹爪标定。',
        '   已接入离线控制器夹具，验证原点同步、恢复后不回长、旧反馈不撤力以及移动目标不受影响。',
        '   没有接入生产控制器；真实 SDK 提交历史与物理负载区间仍需验证。',
        f'4. 完整软件回归：{check[1]}/{check[2]} 组检查通过。物理效果验收仍未通过。','',
        '下一步：补齐真实提交历史与不确定负载场景的离线验证，再安排受保护的真机验证。',
        '本轮未发出新真机动作、未更改真机参数；机械臂维持原有上电保护保持。']
    (p/'progress_review.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(regression=output['regression'],physical_fix_validated=False,J3_held_out_force_error_nm=output['J3_held_out_force_error_nm'])))


if __name__=='__main__':main()
