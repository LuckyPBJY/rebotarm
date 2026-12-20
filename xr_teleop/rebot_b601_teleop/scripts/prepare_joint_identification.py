#!/usr/bin/env python3
"""Prepare reviewed J2/J3 probe blocks. NO live/execute option or device API.

Historical raw poses propose independent load-coverage blocks, never a route
from the current robot. A future owner adapter must bind to fresh native frames,
recheck the local path and obtain the operator's external-clearance confirmation.
"""
import argparse
import csv
from dataclasses import asdict
import hashlib
import html
import json
from pathlib import Path
import sys

import h5py
import numpy as np
import pinocchio as pin

PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.joint_identification import ProbeSettings,make_legs,cruise,JointProbe
from rebot_b601_teleop.feedback_acquisition import FeedbackFrame
from rebot_b601_teleop.mit_delivery import MITSubmissionHistory,SubmittedState
from plan_static_identification import build_geometry,inspect_path


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_paths():
    files=[Path(__file__).resolve(),PACKAGE/'scripts/check_identified_tracking.py',
           PACKAGE/'scripts/plan_static_identification.py']
    files += [PACKAGE/'rebot_b601_teleop'/name for name in (
        'joint_identification.py','joint_controller.py','continuous_load_support.py','continuous_load_test.py',
        'task_space_reference_shaper.py','synchronized_reference_shaper.py','motion_friction.py',
        'modal_velocity_feedback.py','feedback_acquisition.py','feedback_record.py','mit_delivery.py',
        'gravity_ff.py','gravity_model.py','config.py')]
    return files


def build_recorded_controller(live,info,urdf):
    # Importing these mathematical factories does not construct a device.
    from check_identified_tracking import recorded_joint_controller
    from rebot_b601_teleop.gravity_ff import GravityFF
    from rebot_b601_teleop.motion_friction import load_motion_friction
    from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
    from rebot_b601_teleop.continuous_load_test import replace_joint_controller
    gm=live['continuous_load_support']['model'];fm=live['identified_friction']['model']
    if digest(gm['path'])!=gm['sha256'] or digest(fm['path'])!=fm['sha256']:
        raise ValueError('Recorded support/friction model changed')
    model=GravityFF(gm['path'],urdf_path=urdf,allow_unvalidated=True)
    motion,_=load_motion_friction(fm['path'],urdf,expected_hash=fm['sha256'],allow_unvalidated=True)
    old=recorded_joint_controller(live,info,C.ARM_LOWER,C.ARM_UPPER);sync=live['supervised_sync_test']
    old.shaper=SynchronizedReferenceShaper(live['shaper_vmax'],live['shaper_amax'],live['shaper_jmax'],
        omega=live['shaper_omega'],lower=C.ARM_LOWER,upper=C.ARM_UPPER,
        synchronization=sync['synchronization'],target_filter_tau=sync['target_filter_tau_s'],
        target_filter_tau_max=sync['target_filter_tau_max_s'],filter_velocity_tau=sync['filter_velocity_tau_s'],
        filter_speed_scale=sync['filter_speed_scale_rad_s'])
    if live['progress_candidate']['version']!=4 or not live['progress_candidate']['enabled']:
        raise ValueError('This preparation expects the actual recorded V4 baseline')
    result=replace_joint_controller(old,model,progress_candidate=True,motion_friction=motion)
    for name in ('kp','kd','ki','friction_fc','tau_max'):
        np.testing.assert_array_equal(getattr(result,name),live[name])
    for name in ('vmax','amax','jmax','omega'):
        np.testing.assert_array_equal(getattr(result.shaper,name),live['shaper_'+name])
    return result


def synthetic_frame(q,v,tau,number):
    """Test fixture only: no claim of SDK submission or physical movement."""
    end=10_000_000_000+int(number)*20_000_000
    return FeedbackFrame(position=np.r_[q,-1.73],velocity=np.r_[v,0.],torque=np.r_[tau,0.],
        temperature_mos=np.full(7,25.),temperature_rotor=np.full(7,25.),motor_status=np.ones(7,dtype=np.uint8),
        valid=np.ones(7,dtype=np.uint8),sequence=np.full(7,number+1,dtype=np.uint64),
        decoded_age_ns=np.zeros(7,dtype=np.uint64),decoded_time_lower_ns=np.full(7,end-1_000_000,dtype=np.int64),
        decoded_time_upper_ns=np.full(7,end-500_000,dtype=np.int64),fresh=np.ones(7,dtype=np.uint8),
        request_submitted=np.ones(7,dtype=np.uint8),request_error=np.zeros(7,dtype=np.uint8),status=0,
        read_start_ns=end-2_000_000,read_end_ns=end,native_elapsed_ns=2_000_000,capture_offset_ns=0,
        complete=True,issues=())


def preview(center,live,info,urdf,settings,filename=None):
    c=build_recorded_controller(live,info,urdf);c.reset(center)
    # Exercise ordinary startup blending in a purely synthetic stationary rig.
    for _ in range(600):c.step(center,center,.02,np.zeros(6))
    c.enter_hold(center);frame=synthetic_frame(center,np.zeros(6),c._last_command.tau,0)
    history=MITSubmissionHistory(6);history.commit(SubmittedState.capture(c,c._last_command),np.ones(6,bool))
    probe=JointProbe(c,center,frame,frame.read_end_ns,settings,history=history);probe.start()
    maximum_other=0.;maximum_v=np.zeros(6);maximum_a=np.zeros(6);command=c._last_command
    stream=None
    if filename:
        stream=Path(filename).open('x',newline='');writer=csv.writer(stream)
        writer.writerow(['synthetic_feedback','command_submitted','time_s','phase','leg','joint',
            *[f'{prefix}{j}' for prefix in ('raw_motor_rad','raw_velocity','raw_torque') for j in range(1,8)],
            *[f'{prefix}{j}' for prefix in ('target','reference','velocity_ff','torque_ff','gravity','hold_bias','friction_dynamic','friction_carried','modal_tau') for j in range(1,7)]])
    try:
        for number in range(1,25000):
            # Perfect previous-command tracking is only a protocol test fixture.
            # It is not a simulated inertia/friction model or a real recording.
            frame=synthetic_frame(command.pos,command.vel,command.tau,number)
            row=probe.tick(frame,frame.read_end_ns);command=row['command']
            history.begin_tick();history.commit(SubmittedState.capture(c,command),np.ones(6,bool))
            if not probe.confirm_submission(row['command_id'],history):raise AssertionError('Synthetic protocol submission mismatch')
            maximum_v=np.maximum(maximum_v,abs(c.shaper.v));maximum_a=np.maximum(maximum_a,abs(c.shaper.a))
            if row['joint']:
                other=np.arange(6)!=row['joint']-1
                maximum_other=max(maximum_other,float(np.max(abs(command.pos[other]-center[other]))))
            if stream:
                writer.writerow([1,0,number*.02,row['phase'],row['leg_index'],row['joint'],
                    *row['raw_motor_position_rad'],*row['raw_motor_velocity_rad_s'],*row['raw_motor_torque_nm'],
                    *row['target'],*command.pos,*command.vel,*command.tau,*c.gravity_support.frame.applied,*c.hold_bias,
                    *c.motion_friction.dynamic,*c.motion_friction.carried,*c.velocity_feedback.applied])
            if probe.stop_reason:break
        return dict(synthetic_feedback=True,commands_submitted=False,physical_prediction=False,
            completed=probe.stop_reason=='complete',stop_reason=probe.stop_reason,duration_s=number*.02,
            completed_legs=probe.index,maximum_other_reference_drift_deg=float(np.degrees(maximum_other)),
            maximum_reference_speed_rad_s=maximum_v.tolist(),maximum_reference_acceleration_rad_s2=maximum_a.tolist(),
            motor_enabled=False,controller_parameters_unchanged=True)
    finally:
        if stream:stream.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episode',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--deps-dir',type=Path,required=True)
    ap.add_argument('--minimum-proposal-tcp-z',type=float,default=.10,
        help='Offline posture-selection preference relative to robot base; not a live workspace fence or proof of table clearance.')
    args=ap.parse_args();sys.path.insert(0,str(args.deps_dir.resolve()))
    args.output.mkdir(parents=True,exist_ok=True)
    if any(args.output.iterdir()):ap.error('Output must be empty; existing reviews are not overwritten')
    sources={path:path.read_bytes() for path in source_paths()}
    settings=ProbeSettings()
    with h5py.File(args.episode,'r') as f:
        live=json.loads(f.attrs['controller_live']);info=json.loads(f.attrs['controller'])
        urdf=str(f.attrs['urdf_path']);urdf_hash=str(f.attrs['urdf_sha256'])
        if digest(urdf)!=urdf_hash or Path(urdf).resolve()!=Path(C.DEFAULT_REAL_URDF_PATH).resolve():
            raise ValueError('Recorded/current real URDF mismatch')
        s=f['streams/state'];q=s['obs/qpos'][:,:6].astype(float);v=s['obs/qvel'][:,:6].astype(float)
        reference_v=s['cmd/vel_ff'][:];ns=s['t_mono_ns'][:];start=int(f.attrs['start_mono_ns'])
        grip=s['obs/gripper_motor_rad'][:].reshape(-1);flags=s['flags/clutch_active'][:].astype(bool)
        complete=s['feedback_acquisition/complete'][:].astype(bool)
    t=(ns.astype(np.int64)-start)/1e9
    stable=(~flags)&complete&(np.max(abs(v),axis=1)<.03)&(np.max(abs(reference_v),axis=1)<.01)
    stable&=np.all((q>=C.ARM_LOWER)&(q<=C.ARM_UPPER),axis=1)
    stable&=np.all((q[:,1:3]>C.ARM_LOWER[1:3]+settings.amplitude_rad+.02)&
                   (q[:,1:3]<C.ARM_UPPER[1:3]-settings.amplitude_rad-.02),axis=1)
    edges=np.diff(np.r_[False,stable,False].astype(int));candidates=[]
    model,geometry=build_geometry();data=model.createData();fid=model.getFrameId('gripper_tcp')
    for lo,hi in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
        if t[hi-1]-t[lo]<1.5 or np.max(np.diff(t[lo:hi]))>.03:continue
        if np.max(np.ptp(q[lo:hi],axis=0))>np.radians(.2):continue
        # Select one original state; do not manufacture an averaged observation.
        i=int((lo+hi-1)//2);g=pin.computeGeneralizedGravity(model,data,np.r_[q[i],0.,0.])[:6].copy()
        candidates.append(dict(index=i,load=float(abs(g[1])),q=q[i].copy()))
    if len(candidates)<3:raise ValueError('Insufficient stable, interior historical poses')
    if not np.isfinite(args.minimum_proposal_tcp_z):raise ValueError('Invalid proposal-height preference')
    blocks=[];rejected=[];eligible=[]
    for candidate in candidates:
        i=candidate['index'];center=candidate['q'];legs=make_legs(center,settings)
        check=inspect_path([center]+[leg.end for leg in legs],model,geometry,C.gripper_motor_rad_to_travel(grip[i]))
        if check['issues'] or check['minimum_tcp_z_m']<args.minimum_proposal_tcp_z:
            rejected.append(dict(index=i,reason='geometry' if check['issues'] else 'proposal_height_preference',
                minimum_tcp_z_m=check['minimum_tcp_z_m'],issues=check['issues'][:3]))
        else:eligible.append({**candidate,'geometry':check})
    if len(eligible)<3:raise ValueError('Insufficient independent poses after geometry/height review; do not relax silently')
    loads=np.array([c['load'] for c in eligible])
    for label,desired in zip(('low_load','middle_load','high_load'),np.linspace(loads.min(),loads.max(),3)):
        for candidate in sorted(eligible,key=lambda item:abs(item['load']-desired)):
            i=candidate['index'];center=candidate['q']
            if any(np.max(abs(center-np.array(b['center_rad'])))<np.radians(5.) for b in blocks):continue
            legs=make_legs(center,settings);gripper=C.gripper_motor_rad_to_travel(grip[i])
            check=candidate['geometry']
            trial=preview(center,live,info,urdf,settings)
            if not trial['completed']:
                rejected.append(dict(index=i,reason='controller_preview',preview=trial));continue
            pin.framesForwardKinematics(model,data,np.r_[center,gripper,-gripper]);tcp=data.oMf[fid].translation.copy()
            block=dict(id=label,source_state_index=i,source_time_s=float(t[i]),historical_only=True,
                center_rad=center.tolist(),center_deg=np.degrees(center).tolist(),nominal_J2_gravity_abs_nm=candidate['load'],
                tcp_center_m=tcp.tolist(),gripper_motor_rad=float(grip[i]),geometry=check,
                planned_legs=[dict(joint=l.joint+1,speed_rad_s=l.speed_rad_s,begin_rad=l.begin.tolist(),end_rad=l.end.tolist(),
                    label=l.label,duration_s=cruise(l,0.,settings)[4]) for l in legs],preview=trial)
            blocks.append(block)
            preview(center,live,info,urdf,settings,args.output/(label+'_SYNTHETIC_preview.csv'))
            break
        else:raise ValueError(f'No independent reviewed block available for{label}')
    for path,content in sources.items():
        if path.read_bytes()!=content:raise RuntimeError(f'Source changed during preparation:{path}; review not published')
    plan=dict(schema='joint_identification_plan_v1',hardware_accessed=False,live_entry_implemented=False,
        ready_for_live_motion=False,source_episode=str(args.episode.resolve()),urdf_path=urdf,urdf_sha256=urdf_hash,
        controller_live=live,controller_info=info,controller_parameters_changed=False,settings=asdict(settings),
        blocks=blocks,rejected_candidates=rejected,available_stable_candidates=len(candidates),
        proposal_minimum_tcp_z_m=args.minimum_proposal_tcp_z,
        estimated_sampling_s=sum(b['preview']['duration_s'] for b in blocks),
        source_sha256={str(path.relative_to(PACKAGE)):hashlib.sha256(content).hexdigest() for path,content in sources.items()},
        stop_policy={'operator_stop':'latched supported hold','signal_handler_requirement':'enqueue stop; no device call from signal handler',
            'feedback_fault':'retain last complete observation with its original timestamp; stop reference progression',
            'recording_or_submission_fault':'latched supported hold; no automatic retry/resume',
            'completion':'supported hold; no automatic return-to-zero or disable',
            'release':'not implemented here; existing motor owner requires an explicit supported shutdown request'},
        required_before_live=['Explicit user authorization for physical sampling.',
            'A motor-owner adapter using the existing ordered seven-axis feedback and actual per-axis SDK delivery records.',
            'Fresh current-pose binding and local geometry revalidation; historical centers do not authorize relocation.',
            'External clearance confirmation at each independent posture; no automatic transitions between blocks.'],
        limitations=['Geometry is discretely sampled nonadjacent self-collision and physical joint bounds; external objects/table/humans are unmodeled.',
            'The TCP-height threshold is only an offline selection preference relative to the robot base; it neither certifies external clearance nor alters live teleoperation amplitude.',
            'Synthetic previews use perfect previous-command following only to exercise protocol and unchanged controller; they are not plant predictions or real samples.',
            'Motor-reported torque is not an independent load cell; completed sampling does not guarantee unique mass/friction identification.',
            'Load labels express nominal J2 gravity coverage; they do not uniquely mean folded/intermediate/extended geometry.'])
    (args.output/'plan.json').write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n')
    for path,content in sources.items():
        dest=args.output/'source_snapshot'/path.relative_to(PACKAGE);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(content)
    doc='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>J2/J3 专项采样离线准备</title><style>body{font:16px/1.7 system-ui;max-width:1150px;margin:30px auto;padding:15px}td,th{padding:8px;border:1px solid #ccc}table{border-collapse:collapse}pre{white-space:pre-wrap}.notice{padding:16px;background:#fff0d0}</style><h1>J2/J3 专项采样准备</h1><p class="notice">仅离线准备，未访问真机。历史姿态不是当前起点，也不是移动许可。此入口没有使能、执行、回零或卸力功能。</p><p>保持录制中的MIT控制器、增益、整形、重力和摩擦策略。每个姿态独立进行J2/J3各两档速度、双向往返；其余关节目标保持。目标幅度±6°，目标速度0.02/0.04rad/s，每段含至少1秒匀速区，停留2秒。所有阶段都保留原始反馈与指令来源。</p><table><tr><th>区块</th><th>历史时间(s)</th><th>J2名义重力(N·m)</th><th>各关节角(°)</th><th>局部路径最低TCP Z(m)</th><th>纯程序预演时间(s)</th></tr>'''
    for b in blocks:
        doc+='<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in (b['id'],round(b['source_time_s'],3),round(b['nominal_J2_gravity_abs_nm'],3),[round(x,2) for x in b['center_deg']],round(b['geometry']['minimum_tcp_z_m'],3),b['preview']['duration_s']))+'</tr>'
    doc+='</table><p>总纯采样预演约'+str(round(plan['estimated_sampling_s']/60,1))+'分钟，不含人工定位、检查和异常停留。预演CSV明确标记SYNTHETIC，command_submitted=0，不用于训练或参数拟合。</p><h2>停止与退出</h2><p>人工停止、反馈无效/不推进、周期过长、写盘/提交故障、超速、未采样关节明显移动等都会锁定带支撑保持。停止后不自行继续，不自动回零或失能。实际停机卸力由未来接入的原控制程序执行，并需要操作者明确请求。</p><h2>接真机前仍需完成</h2><ul>'+''.join('<li>'+html.escape(x)+'</li>' for x in plan['required_before_live'])+'</ul><p><a href="plan.json">完整计划与源码指纹</a></p></html>'
    (args.output/'review.html').write_text(doc)
    print(json.dumps(dict(output=str(args.output.resolve()),hardware_accessed=False,live_entry_implemented=False,
        blocks=len(blocks),estimated_sampling_s=plan['estimated_sampling_s'],rejected=len(rejected)),indent=2))


if __name__=='__main__':main()
