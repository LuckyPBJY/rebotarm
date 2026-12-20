#!/usr/bin/env python3
"""Publish reproducible offline comparisons without claiming a physical fix."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import h5py
import numpy as np
import os
os.environ.setdefault('MPLCONFIGDIR','/tmp/rebotarm-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir',type=Path,required=True)
    args=parser.parse_args();p=args.analysis_dir.resolve();out=p/'offline_fix'
    read=lambda path:json.loads(path.read_text())
    original=read(p/'report.json');a=dict(np.load(p/'analysis_arrays.npz'));t=a['t'];follow=a['following']
    end=np.minimum(np.searchsorted(t,t+.2),len(t)-1)
    bad=np.r_[0,np.cumsum(~follow)]
    valid=(bad[end+1]-bad[np.arange(len(t))]==0)&(t[end]-t>=.19)
    upward=valid&((a['goal'][end,2]-a['goal'][:,2])>.005)
    fixed=[];geometry={}
    for directory in sorted(out.iterdir()):
        if not (directory/'reference_geometry.npz').exists():continue
        r=read(directory/'replay_report.json');g=dict(np.load(directory/'reference_geometry.npz'))
        reference=g['reference'];delta=(reference[end,2]-reference[:,2])*1000
        row=dict(name=directory.name,report=str((directory/'replay_report.json').relative_to(out)),
            opposite_upward_200ms_overlapping_windows=int(np.count_nonzero(upward&(delta< -3))),
            max_reference_down_in_up_window_mm=float(max(0.,np.max(-delta[upward]))),
            reference_goal_distance_mm_p50_p95_max=np.percentile(np.linalg.norm(reference[follow]-a['goal'][follow],axis=1)*1000,[50,95,100]).tolist(),
            reference_position_bound_rows=r['position_bound_rows'],payload_limit_rows=r['command_payload_limit_rows'],
            hold_emergency_rows=r['emergency_rows'],selected_windows=[])
        for sec in (54.123614013,214.768185098,248.48793932):
            i=int(np.argmin(abs(t-sec)));row['selected_windows'].append(dict(start_s=float(t[i]),end_s=float(t[end[i]]),
                reference_z_delta_mm=float(delta[i]),task_z_delta_mm=float((a['goal'][end[i],2]-a['goal'][i,2])*1000)))
        fixed.append(row);geometry[directory.name]=reference
    conditional=[]
    for name in ('conditional_full_episode','feedback_progress_full_episode'):
        r=read(out/name/'closed_loop_report.json')
        for case in r['results']:
            conditional.append(dict(name=case['mode'],report=name+'/closed_loop_report.json',
                reference_actual_distance_mm_p50_p95_max=case['reference_error_active_mm_p50_p95_max'],
                opposite_upward_overlapping_windows=case['overlapping_target_up_actual_down_windows'],
                max_down_in_up_window_mm=case['maximum_actual_down_in_up_window_mm'],
                maximum_boundary_excess_deg=max(case['actual_bound_excess_deg_max']),
                guard_rows=case['guard_rows'],unknown_load_policy=case['unknown_load_policy']))
    baseline=read(out/'baseline_after_changes/replay_report.json')
    with h5py.File(original['episode'],'r') as episode:
        urdf=Path(episode.attrs['urdf_path']);urdf_hash=hashlib.sha256(urdf.read_bytes()).hexdigest()
        if urdf_hash!=episode.attrs['urdf_sha256']:raise AssertionError('URDF changed')
    if baseline['position_vs_recorded_deg_max']!=0. or baseline['ff_vs_recorded_nm_max']>1e-4:
        raise AssertionError('Original controller reproduction failed')
    checks=(out/'offline_checks.log').read_text()
    if 'Offline checks: 39/39 passed' not in checks:raise AssertionError('Checks not complete')
    report=dict(hardware_started=False,real_controller_parameters_changed=False,
        observations_interpolated=False,original_episode_modified=False,urdf_sha256=urdf_hash,
        physical_sag_root_fix_complete=False,control_candidate_promoted=False,
        runtime_engineering_changes=['Bounded independent diagnostic CSV process, initialized before enable.',
            'CSV formatting, disk writes and CSV vibration monitor moved off the control thread.',
            'Queue full/worker death/write failure latch a diagnostic fault; control does not wait for diagnostic close.',
            'After-submit tune/telemetry/profile/record timings recorded separately.'],
        original_reproduction=baseline,fixed_feedback_reference_comparisons=fixed,
        conditional_own_feedback_comparisons=conditional,
        regression=dict(suites_passed=39,log='offline_checks.log',contract_episode=original['episode'],
            deleted_original_fixture_recreated=False),
        profile_migration=read(out/'profile_source_migration.json'),
        diagnostic_transport=read(out/'telemetry_benchmark/benchmark.json'),
        limitations=['Fixed-feedback replays compare references/forces, not new physical movement.',
            'The coupled model uses nominal URDF inertia, a fitted kinetic-friction law and assumed stiction/latency; it underpredicts the severe measured sag in selected windows.',
            'Opposite-direction windows overlap and include bounded braking/lag during operator reversals; their counts are not independent physical failures.',
            'Best conditional candidates still have reverse windows and strict boundary counterexamples. None is promoted to hardware.',
            'Offline diagnostic transport timing does not prove elimination of the recorded 107ms whole-control pauses.',
            'The old deleted episode remains unavailable. Recorded-contract regression explicitly uses the new existing episode.'])
    (out/'review.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(16,4.5),constrained_layout=True)
    for ax,sec in zip(axes,(54.123614013,214.768185098,248.48793932)):
        select=(t>=sec-.5)&(t<=sec+.65)
        ax.plot(t[select],a['goal'][select,2]*1000,label='Task target',color='black')
        for name in ('baseline_after_changes','task_path_trial','task_path_gain5_pose','task_path_continuation'):
            ax.plot(t[select],geometry[name][select,2]*1000,label=name)
        ax.set_title(f'{sec:.2f}s');ax.set_xlabel('Time since record start (s)');ax.set_ylabel('Reference TCP Z (mm)');ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7);fig.savefig(out/'reference_comparison.png',dpi=145);plt.close(fig)
    def table(rows,keys):
        return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(str(row[k]))+'</td>' for k in keys)+'</tr>' for row in rows)+'</table>'
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>031549 离线优化与验证</title><style>body{font:16px/1.7 system-ui;max-width:1250px;margin:30px auto;padding:16px}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:8px}img{max-width:100%}.notice{background:#fff3da;padding:16px}pre{white-space:pre-wrap}</style>
    <h1>031549 / ep_0000：离线优化与验证</h1><p class="notice">未启动真机。诊断写盘已与控制循环分离，39组回归通过。控制候选仍存在反向窗口和边界反例，未接入真机；不能称为下沉已根治。</p>
    <h2>已完成的工程修复</h2><p>逐拍CSV格式化、写盘与抖动窗口分析由独立进程处理；使能前准备，卸力后关闭。诊断队列满、进程退出或写盘失败均显式报错，不等待磁盘。补充分项耗时，继续定位长周期。原控制器位置输出仍精确复现，增益、运动上限、URDF与夹爪标定保持。</p>
    <h2>固定原实测反馈：参考轨迹对比</h2><p>只比较命令参考，不能从中推算新真机位移。改善两个片段却使其他片段退化的候选未被选择。</p>'''
    doc+=table(fixed,['name','opposite_upward_200ms_overlapping_windows','max_reference_down_in_up_window_mm','reference_goal_distance_mm_p50_p95_max'])
    doc+='<img src="reference_comparison.png"><h2>耦合模型中的整段闭环对比</h2><p>下表是有假设的模型结果，非真机验收。输入为相同的已录制关节目标，各控制器使用自己的模型反馈；反向窗口互相重叠。</p>'
    doc+=table(conditional,['name','reference_actual_distance_mm_p50_p95_max','opposite_upward_overlapping_windows','max_down_in_up_window_mm','maximum_boundary_excess_deg'])
    doc+='<h2>证据与限制</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in report['limitations'])+'</ul><p><a href="review.json">完整机器可读报告</a> · <a href="offline_checks.log">回归日志</a> · <a href="support_identification/support_fit_report.json">跨录制重力/摩擦拟合</a> · <a href="independent_low_speed_friction.json">低速阻力验证</a></p></html>'
    (out/'review.html').write_text(doc)
    print('Offline review saved:',out/'review.html')


if __name__=='__main__':main()
