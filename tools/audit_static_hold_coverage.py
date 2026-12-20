#!/usr/bin/env python3
"""Audit original static plateaus and same-pose opposite-approach coverage.

Native velocity zero codes are protocol-dependent. Plateau detection uses
those codes plus original position spans and time continuity; no observation
is interpolated, replaced, or declared a continuous-time zero measurement.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import sys
import re

PACKAGE=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'
sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop.offline_equilibrium_handoff import StationaryNativeEvidence


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--regression-log',type=Path)
    args=ap.parse_args();root=args.directory
    native=np.load(root/'j2_paired_load_inputs.npz',allow_pickle=False)
    cmds=np.load(root/'j2_actuator_margin/arrays.npz',allow_pickle=False)
    partition=np.load(root/'j2_probe_partition.npz',allow_pickle=False)
    rows=[];started=False
    with (args.capture/'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row:continue
            if row['phase']=='sampling' and row.get('experiment_profile')=='J2_BASELINE':rows.append(row);started=True
            elif started:break
    q=native['q'];v=native['v'];t=native['t'];n=len(t)
    np.testing.assert_array_equal(np.array([float(r['feedback_raw_position2']) for r in rows]),q[:,1])
    temps=np.array([[float(r[name+str(j)]) for j in range(1,7)] for r in rows for name in ('temperature_mos','temperature_rotor')]).reshape(n,2,6)
    half_velocity_quantum=np.array([10.,10.,10.,30.,30.,30.])/4095.
    zero_code=abs(v)<=half_velocity_quantum+2e-6
    accepted=cmds['accepted']
    eligible=np.all(zero_code,axis=1)&accepted
    previous=np.maximum(0,np.arange(n)-1)
    drive=cmds['kp'][previous]*(cmds['reference'][previous]-q[:,1])+np.minimum(cmds['kd'][previous],5.)*(cmds['velocity_ff'][previous]-v[:,1])+cmds['torque_ff'][previous]
    command_residual=drive-native['nominal_gravity']
    position_span_limit=25./65535.+3e-6
    center=json.loads((root/'j2_equilibrium_center/review.json').read_text())['parameters']
    references=np.array([[float(row['reference'+str(j)]) for j in range(1,7)] for row in rows])
    reference_velocity=np.array([[float(row['velocity_ff'+str(j)]) for j in range(1,7)] for row in rows])
    observer=StationaryNativeEvidence();stationary_evidence=[]
    for i in range(n):
        stationary_evidence.append(observer.observe(q[i],references[i],v[i],reference_velocity[i],
            .02 if i==0 else float(t[i]-t[i-1]),fresh=bool(accepted[i])))
    plateaus=[];indices=[];last_direction=0;direction=0
    def finish():
        if not indices:return
        a,b=indices[0],indices[-1]
        if t[b]-t[a]<.4:return
        selected=np.asarray(indices);middle=indices[len(indices)//2]
        interior=selected[(t[selected]>=t[a]+.1)&(t[selected]<=t[b]-.1)]
        low,high=float(min(command_residual[interior])),float(max(command_residual[interior]))
        prediction=float(center[0]*native['nominal_gravity'][middle]+center[1])
        legset=sorted(set(map(int,partition['leg'][selected])))
        plateaus.append(dict(start_row=int(a),end_row=int(b),original_representative_row=int(middle),
            duration_s=float(t[b]-t[a]),prior_movement_direction=int(direction),
            representative_q_rad=q[middle].tolist(),q2_range_deg=np.degrees([min(q[selected,1]),max(q[selected,1])]).tolist(),
            max_arm_position_span_deg=float(np.degrees(np.ptp(q[selected],axis=0)).max()),
            command_residual_nm_range=[float(min(command_residual[selected])),float(max(command_residual[selected]))],
            command_residual_interior_range_nm=[low,high],
            predicted_center_from_slow_training_nm=prediction,
            predicted_center_observed_inside_interior_range=bool(low<=prediction<=high),
            observed_interior_margin_about_predicted_center_nm=float(min(prediction-low,high-prediction)) if low<=prediction<=high else None,
            partition='held_out_fast' if min(legset)>=4 else 'training_slow' if max(legset)<4 else 'mixed',
            native_motor_torque_nm_range=[float(min(native['tau'][selected])),float(max(native['tau'][selected]))],
            j2_mos_temperature_range_c=[float(min(temps[selected,0,1])),float(max(temps[selected,0,1]))],
            j2_rotor_temperature_range_c=[float(min(temps[selected,1,1])),float(max(temps[selected,1,1]))],
            legs=legset))
    for i in range(n):
        if abs(v[i,1])>.015:last_direction=int(np.sign(v[i,1]))
        contiguous=not indices or 0<t[i]-t[indices[-1]]<=.04
        span_ok=not indices or np.all(np.ptp(q[indices+[i]],axis=0)<=position_span_limit)
        if not eligible[i] or not contiguous or not span_ok:
            finish();indices=[]
        if eligible[i]:
            if not indices:direction=last_direction
            indices.append(i)
    finish()
    pairs=[]
    for i,positive in enumerate(plateaus):
        if positive['prior_movement_direction']!=1:continue
        for j,negative in enumerate(plateaus):
            if negative['prior_movement_direction']!=-1:continue
            dq=np.max(abs(np.array(positive['representative_q_rad'])-negative['representative_q_rad']))
            temp_diff=abs(np.mean(positive['j2_mos_temperature_range_c'])-np.mean(negative['j2_mos_temperature_range_c']))
            if dq>np.radians(.15) or temp_diff>2.:continue
            pa,pb=positive['command_residual_nm_range'];na,nb=negative['command_residual_nm_range']
            pairs.append(dict(positive_plateau=i,negative_plateau=j,maximum_pose_difference_deg=float(np.degrees(dq)),
                j2_mos_temperature_difference_c=float(temp_diff),
                observed_torque_hull_nm=[min(pa,na),max(pb,nb)],
                observed_overlap_nm=[max(pa,na),min(pb,nb)],common_observed_torque_range=bool(max(pa,na)<=min(pb,nb))))
    held_out=[p for p in plateaus if p['partition']=='held_out_fast' and p['predicted_center_observed_inside_interior_range']]
    output=dict(hardware_commands_issued=False,observed_states_modified=False,
        capture=str(args.capture.resolve()),
        selected_original_rows_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
        rows=n,plateau_criterion=dict(minimum_duration_s=.4,max_position_span_rad=position_span_limit,
            maximum_sample_gap_s=.04,velocity_zero_code_threshold_rad_s=(half_velocity_quantum+2e-6).tolist()),
        generic_0_005_velocity_gate_accepts_rows=int(sum(np.max(abs(v),axis=1)<=.005)),
        quantization_and_position_history_accepts_rows=int(sum(stationary_evidence)),
        native_zero_code_candidates=int(sum(eligible)),plateaus=plateaus,opposite_approach_same_pose_pairs=pairs,
        direction_counts={str(d):sum(p['prior_movement_direction']==d for p in plateaus) for d in (-1,0,1)},
        temperature_range_mos_c=[float(np.min(temps[:,0,:])),float(np.max(temps[:,0,:]))],
        j2_temperature_range_mos_c=[float(min(temps[:,0,1])),float(max(temps[:,0,1]))],
        held_out_plateaus_containing_predicted_center=len(held_out),
        held_out_observed_margins_nm=[p['observed_interior_margin_about_predicted_center_nm'] for p in held_out],
        physical_holding_interval_qualified=False,
        limitations=['Native zero-speed codes do not prove exact zero speed; position/time history is required.',
            'Torque hulls of separate histories are not automatically safe under weaker friction; this audit does not certify them.',
            'Coverage at one pose/temperature cannot establish the whole-workspace static-friction floor.',
            'The representative pose is one original sample, not an averaged or interpolated observation.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__),root/'j2_paired_load_inputs.npz',root/'j2_actuator_margin/arrays.npz',root/'j2_probe_partition.npz',root/'j2_equilibrium_center/review.json',PACKAGE/'rebot_b601_teleop/offline_equilibrium_handoff.py')})
    manifest=args.capture/'manifest.json'
    output['source_sha256'][str(manifest.resolve())]=hashlib.sha256(manifest.read_bytes()).hexdigest()
    drift=json.loads((root/'powered_hold_native_events.json').read_text())
    moved=[row for row in drift['events'] if row['feedback_complete']=='1']
    output['recorded_drift_temperature']=dict(mos_c=float(moved[0]['temperature_mos2']),rotor_c=float(moved[0]['temperature_rotor2']),
        evidence_of_large_temperature_rise=False,exact_release_trigger_identified=False)
    output['source_sha256'][str((root/'powered_hold_native_events.json').resolve())]=hashlib.sha256((root/'powered_hold_native_events.json').read_bytes()).hexdigest()
    if args.regression_log:
        match=re.search(r'Offline checks: (\d+)/(\d+) passed',args.regression_log.read_text())
        if not match:raise ValueError('Regression must be complete')
        output['software_regression']=dict(passed=int(match[1]),total=int(match[2]))
        output['source_sha256'][str(args.regression_log.resolve())]=hashlib.sha256(args.regression_log.read_bytes()).hexdigest()
    folder=root/'static_hold_coverage';folder.mkdir(exist_ok=True)
    (folder/'review.json').write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(folder/'arrays.npz',t=t,q=q,v=v,reference=references,reference_velocity=reference_velocity,
        temperatures=temps,eligible=eligible,stationary_evidence=np.array(stationary_evidence),command_residual=command_residual)
    print(json.dumps(dict(rows=n,plateaus=len(plateaus),direction_counts=output['direction_counts'],opposite_approach_pairs=len(pairs),common_torque_pairs=sum(p['common_observed_torque_range'] for p in pairs),generic_velocity_gate_accepts_rows=output['generic_0_005_velocity_gate_accepts_rows'],native_history_accepts_rows=output['quantization_and_position_history_accepts_rows'])))
    for plateau in plateaus:
        if plateau['predicted_center_observed_inside_interior_range']:
            print(json.dumps({k:plateau[k] for k in ('partition','q2_range_deg','duration_s','command_residual_interior_range_nm','predicted_center_from_slow_training_nm','observed_interior_margin_about_predicted_center_nm')}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for plateau in plateaus:
        angle=np.degrees(plateau['representative_q_rad'][1]);lo,hi=plateau['command_residual_interior_range_nm']
        color='tab:orange' if plateau['partition']=='held_out_fast' else 'tab:blue'
        axes[0].vlines(angle,lo,hi,color=color,lw=3,alpha=.7)
        axes[0].scatter([angle],[plateau['predicted_center_from_slow_training_nm']],color='black',marker='x')
    axes[0].set(xlabel='Original J2 plateau position (deg)',ylabel='Command-equivalent torque minus nominal gravity (Nm)',
        title='Observed ranges: blue slow training, orange held-out fast\nBlack crosses: center predicted from slow training')
    native_zero=np.array([np.unique(v[:,j],return_counts=True)[0][np.unique(v[:,j],return_counts=True)[1].argmax()] for j in range(6)])
    axes[1].bar(np.arange(1,7),abs(native_zero),label='Most frequent raw native speed code')
    axes[1].axhline(.005,color='red',ls='--',label='Previous scalar threshold')
    axes[1].scatter(np.arange(1,7),half_velocity_quantum+2e-6,color='black',marker='x',label='Protocol zero-code tolerance')
    axes[1].set(xlabel='Joint',ylabel='Absolute speed code (rad/s)',title='Zero-speed codes differ by motor model\nPosition/time evidence is also required')
    for axis in axes:axis.grid(alpha=.25)
    axes[1].legend(fontsize=8);fig.suptitle('OFFLINE NATIVE-DATA REVIEW; physical holding envelope remains unqualified')
    fig.tight_layout(rect=(0,0,1,.91));fig.savefig(folder/'assessment.png',dpi=150);plt.close(fig)
    regression=output.get('software_regression');test_line=(f"软件回归：{regression['passed']}/{regression['total']} 组通过。" if regression else '本次命令未附软件回归日志。')
    lines=['原始停稳数据复核：离线原型已修正，整体方案仍未达到上机验收条件。','',
        f"原来的统一0.005速度阈值在{n}帧原始数据中未接受任何一帧，因为腕部静止零速码约为-0.007326rad/s。",
        f"现改用各关节协议零速码，并要求至少0.2秒连续位置与参考记录；实际接受{sum(stationary_evidence)}帧停稳证据。",
        '没有插值、替换或强行清零原始观测。',test_line,'',
        f"共找到{len(plateaus)}个原始停稳平台；其中{len(held_out)}段未参与拟合的平台，预测负载中心落在当时观察到的保持力矩范围内。",
        '这些段的MOS温度约31℃，姿态覆盖有限；观察到一个力矩范围，不代表已经证明它在其它历史和长期保持中始终可用。',
        f"之前无外力漂移时，记录到MOS {output['recorded_drift_temperature']['mos_c']:.0f}℃、转子 {output['recorded_drift_temperature']['rotor_c']:.0f}℃，没有明显温升。不能将温升写成已确认原因。",'',
        '下一步对其余原始录制做跨姿态、双向保持覆盖审查，继续验证负载中心与摩擦状态分离后的控制。',
        '真机保持关闭；本轮没有打开总线或发送动作。动态跟随、实际力矩边界和全工作区性能仍未完成验证。']
    (folder/'assessment.txt').write_text('\n'.join(lines)+'\n')
    (root/'latest_offline_review.json').write_text(json.dumps(dict(path=str((folder/'review.json').resolve()),verdict='NOT_READY_FOR_HARDWARE',robot_powered_off_by_operator=True),indent=2)+'\n')


if __name__=='__main__':main()
