#!/usr/bin/env python3
"""Keep conditional success separate from the failed observed-error budget."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--regression-log',type=Path,required=True)
    args=ap.parse_args();root=args.directory
    old=json.loads((root/'projection_uncertainty_stress/review.json').read_text())
    new=json.loads((root/'equilibrium_handoff_stress/review.json').read_text())
    actuator=json.loads((root/'j2_actuator_margin/review.json').read_text())
    match=re.search(r'Offline checks: (\d+)/(\d+) passed',args.regression_log.read_text())
    if not match:raise ValueError('Need completed regression')
    package=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop';sys.path.insert(0,str(package))
    from rebot_b601_teleop.offline_equilibrium_handoff import StaticEquilibriumHandoff
    low=np.zeros(6);high=np.zeros(6);floor=np.zeros(6);motor=np.zeros(6)
    low[1],high[1]=new['load_interval_nm'];floor[1]=new['assumed_static_friction_floor_nm']
    motor[1]=actuator['uncompensated_point_residual_max_nm']
    gate=StaticEquilibriumHandoff(low,high,floor,axes=(1,),actuation_uncertainty_nm=motor)
    bias=np.zeros(6);bias[1]=.892789291
    decision=gate.step(bias,bias,np.zeros(6),np.zeros(6),calibration_qualified=True,additional_force_nm=np.zeros(6))
    if decision.qualified_axes[1] or np.any(decision.bias!=bias):
        raise ValueError('Known insufficient force budget did not reject handoff')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    baseline=[r for r in old['results'] if r['policy']=='original' and not r['out_of_interval']]
    counts=[sum(not r['drift_below_0_1deg'] for r in baseline),old['within_interval_projection_drift_failures'],new['evaluated_cases']-new['passed_cases']]
    axes[0].bar(['Original','Retirement only','Equilibrium center'],counts,color=['grey','tab:orange','tab:blue'])
    axes[0].set(ylabel='Failed cases out of27',title='Same conditional fixture; zero actuator error')
    rows=['Ideal fixture','Offline corrected point model','Current command point model']
    extra=np.array([0.,actuator['held_out_stationary_point_residual_max_nm'],actuator['uncompensated_point_residual_max_nm']])
    radius=new['force_uncertainty_radius_nm'];margin=.02;y=np.arange(3)
    axes[1].barh(y,np.full(3,radius),label='Load interval radius')
    axes[1].barh(y,np.full(3,margin),left=radius,label='Design margin')
    axes[1].barh(y,extra,left=radius+margin,label='Observed point error',color='tab:red')
    axes[1].axvline(.39,color='black',ls='--',label='Assumed static floor0.39Nm')
    axes[1].set(yticks=y,yticklabels=rows,xlabel='Minimum force budget (Nm)',title='Observed-error budget rejects hardware handoff')
    axes[1].legend(fontsize=8);axes[0].grid(axis='y',alpha=.25);axes[1].grid(axis='x',alpha=.25)
    fig.suptitle('OFFLINE: conditional holding improved; physical readiness is NOT established')
    fig.tight_layout(rect=(0,0,1,.92));folder=root/'equilibrium_handoff_review';folder.mkdir(exist_ok=True)
    fig.savefig(folder/'assessment.png',dpi=150);plt.close(fig)
    files=[Path(__file__),args.regression_log,root/'projection_uncertainty_stress/review.json',
        root/'equilibrium_handoff_stress/review.json',root/'j2_actuator_margin/review.json',
        package/'rebot_b601_teleop/offline_equilibrium_handoff.py',
        package/'rebot_b601_teleop/offline_support_projection.py',
        package/'scripts/check_offline_equilibrium_handoff.py']
    output=dict(verdict='NOT_READY_FOR_HARDWARE',robot_powered_off_by_operator=True,
        old_owner_process_stopped=True,hardware_commands_issued=False,
        physical_model_or_controller_parameters_installed=False,
        software_regression=dict(passed=int(match[1]),total=int(match[2])),
        conditional_holding=dict(cases=new['evaluated_cases'],passed=new['passed_cases'],
            previous_retirement_failures=old['within_interval_projection_drift_failures'],
            actuation_uncertainty_zero_is_fixture_assumption=True,
            calibration_interval_derived_from_same_population_as_load_cases=True),
        observed_force_budget=dict(load_radius_nm=radius,design_margin_nm=.02,
            raw_command_point_error_max_nm=float(extra[2]),
            offline_corrected_point_error_max_nm=float(extra[1]),
            encoder_correction_installed_on_hardware=False,
            required_static_floor_nm=radius+margin+float(extra[2]),
            assumed_fixture_static_floor_nm=.39,
            real_static_floor_independently_qualified=False,
            admission_rejected_by_actual_kernel=True),
        runtime_candidate_enabled=False,physical_solution_validated=False,
        next_offline_work='Assess pose- and temperature-dependent bidirectional holding-torque intervals from existing native recordings, rather than treating an assumed friction floor as measured.',
        scope_limits=['Static holding only; dynamic following, full-workspace operation and actual motor-loop transients remain unproven.',
            'Observed point-error maxima are minimum evidence for an uncertainty budget, not certified worst-case upper bounds.',
            'Synthetic load/friction cases and software checks do not qualify live hardware.',
            'Handoff is refused without qualified actuation bounds, fresh stationary state and adequate budget for spring/integral/other forces.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    (folder/'assessment.json').write_text(json.dumps(output,indent=2)+'\n')
    lines=['联合方案离线评测：有进展，当前仍不满足上机条件。','',
        f'软件回归：{match[1]}/{match[2]} 组通过。',
        f"在原来的27组理想保持工况中，负载区间中心方案通过 {new['passed_cases']}/27，原清退摩擦方案仍有3组失败。",
        '这里假定驱动误差为零、负载区间可信、静摩擦下界为0.390N·m；不是独立的物理验证。','',
        f"负载不确定半宽 {radius:.3f} + 预留0.020 + 当前实测指令误差最大 {extra[2]:.3f}，最低需要 {radius+margin+extra[2]:.3f}N·m 的静摩擦下界。",
        '现有0.390N·m仅是假设，无法满足这个预算，真实下界也未完成独立认证。',
        f"离线重建编码并校正后，误差最大仍约 {extra[1]:.3f}N·m；这个校正尚未接入真实控制链。",
        '准入检查已写入代码：缺少驱动误差上界，或位置弹簧、积分等附加力矩占用过多余量，都会拒绝切换。','',
        '下一步继续从已有原始记录评估不同姿态、温度下双向可保持力矩的范围，避免把假设的摩擦下界当作实测事实。',
        '真机由用户关闭，旧控制程序已退出。本轮没有打开总线、使能电机或执行新动作。',
        '动态跟随、全工作区与真实电机内环尚未验证，不能宣称已根治。']
    (folder/'assessment.txt').write_text('\n'.join(lines)+'\n')
    (root/'latest_offline_review.json').write_text(json.dumps(dict(path=str((folder/'assessment.json').resolve()),verdict=output['verdict'],robot_powered_off_by_operator=True),indent=2)+'\n')
    print(json.dumps(dict(verdict=output['verdict'],software_regression=output['software_regression'],conditional_passed=new['passed_cases'],actual_admission_rejected=True)))


if __name__=='__main__':main()
