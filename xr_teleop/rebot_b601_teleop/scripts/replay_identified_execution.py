#!/usr/bin/env python3
"""Offline full MIT-law replay using a verified frozen or current runtime.

This compares forces under immutable measured feedback. It is not a prediction
of new robot motion, and imports no device constructors into an active robot.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import h5py,numpy as np


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('episode','analysis-dir','output','deps-dir'):ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--runtime-dir',type=Path,default=Path(__file__).resolve().parents[1])
    ap.add_argument('--load-model',type=Path);ap.add_argument('--friction-model',type=Path)
    ap.add_argument('--diagnose-reference',action='store_true',
                    help='Save raw IK, filtered endpoint and native reference geometry separately.')
    ap.add_argument('--allow-cartesian-detour',action='store_true',
                    help='Offline experiment: remove only the joint-distance monotonicity condition.')
    ap.add_argument('--task-path-trial',action='store_true',help='Offline-only requested-pose/path-direction candidate.')
    ap.add_argument('--task-path-gain',type=float,default=15.,help='Explicit offline task-path trial gain, never changes profiles.')
    ap.add_argument('--task-path-pose-check',action='store_true',help='Reject trial samples worsening either translation or rotation against native.')
    ap.add_argument('--task-path-continuation',action='store_true',help='Compare full candidate/native continuations before accepting task corrections.')
    a=ap.parse_args();sys.path[:0]=[str(a.deps_dir.resolve()),str(a.runtime_dir.resolve())]
    from rebot_b601_teleop import config as C
    from rebot_b601_teleop.continuous_load_test import replace_joint_controller
    from rebot_b601_teleop.continuous_load_support import GravityFrame
    from rebot_b601_teleop.joint_controller import JointController,Command
    from rebot_b601_teleop.gravity_ff import GravityFF
    from rebot_b601_teleop.motion_friction import load_motion_friction
    from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
    if a.diagnose_reference:
        # Observe the native proposal before the task-space override, without
        # changing its numerics or asking the live controller for new feedback.
        original_step=SynchronizedReferenceShaper.step
        def observe_native(shaper,target,period):
            result=original_step(shaper,target,period)
            shaper._offline_native_p=shaper.p.copy()
            return result
        SynchronizedReferenceShaper.step=observe_native
    b=dict(np.load(a.analysis_dir/'analysis_arrays.npz'));tele=dict(np.load(a.analysis_dir/'telemetry_arrays.npz'));n=len(b['t'])
    with h5py.File(a.episode) as f:
        meta=json.loads(f.attrs['controller_live']);urdf=Path(f.attrs['urdf_path'])
        frame_name=str(f.attrs['ee_frame'])
    def vector(prefix):return np.array([tele[f'{prefix}{j}'] for j in range(1,7)]).T
    q=b['q'];vel=vector('qvel');dt=tele['reference_dt_exact'];goals=vector('target_exact')
    positions=vector('reference_p_exact');velref=vector('reference_v_exact');acc=vector('reference_a_exact')
    assert not b['following'][0] and np.max(abs(np.r_[velref[0],acc[0]]))<1e-10,'Stationary initial hold required'
    model=GravityFF(a.load_model or meta['continuous_load_support']['model']['path'],urdf_path=urdf,allow_unvalidated=True)
    motion,fric_info=load_motion_friction(a.friction_model or meta['identified_friction']['model']['path'],urdf,allow_unvalidated=True)
    old=JointController(6,kp=meta['kp'],kd=meta['kd'],ki=meta['ki'],vmax=meta['shaper_vmax'][0],
        omega=meta['shaper_omega'],amax=meta['shaper_amax'],jmax=meta['shaper_jmax'],
        enable_hold_transfer=True,continuous_limit_guard=True,joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
        friction_comp=meta['friction_comp'],friction_fc=meta['friction_fc'],friction_ke=meta['friction_ke'],
        friction_kv=meta['friction_kv'],friction_rate=meta['friction_rate'],
        dynamic_friction_rate=meta['dynamic_friction_rate_nm_s'],smooth_velocity_limit=True)
    settings=meta['supervised_sync_test']
    old.shaper=SynchronizedReferenceShaper(meta['shaper_vmax'],meta['shaper_amax'],meta['shaper_jmax'],
        omega=meta['shaper_omega'],lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization=settings['synchronization'],
        target_filter_tau=settings['target_filter_tau_s'],target_filter_tau_max=settings['target_filter_tau_max_s'])
    c=replace_joint_controller(old,model,progress_candidate=True,motion_friction=motion);c.reset(positions[0])
    if a.task_path_trial:
        from rebot_b601_teleop.offline_task_path_shaper import TaskPathReferenceShaper, TaskPathContinuationShaper
        shaper_type=TaskPathContinuationShaper if a.task_path_continuation else TaskPathReferenceShaper
        c.shaper=shaper_type(meta['shaper_vmax'],meta['shaper_amax'],meta['shaper_jmax'],
            omega=meta['shaper_omega'],lower=C.ARM_LOWER,upper=C.ARM_UPPER,
            synchronization=settings['synchronization'],target_filter_tau=settings['target_filter_tau_s'],
            target_filter_tau_max=settings['target_filter_tau_max_s'],model=model.model,frame_name=frame_name,
            task_gain=a.task_path_gain,pose_progress_guard=a.task_path_pose_check)
        c.shaper.reset(positions[0])
    if a.allow_cartesian_detour:c.shaper.joint_distance_guard=False
    raw=c.gravity_support.validate_pose(q[0]);record_g=vector('gapplied')[0];initial_bias=vector('hold_bias')[0]+record_g-raw
    c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6));c.seed_residual(q[0],initial_bias)
    extra=vector('velocity_feedback_tau')[0]
    c._fric_static=b['ff'][0]-raw-initial_bias-extra
    c._holding=True;c._last_command=Command(positions[0].copy(),velref[0].copy(),c.kp.copy(),c.kd.copy(),b['ff'][0].copy())
    motion.last_direction=vector('identified_friction_direction')[0].copy()
    motion.carried=vector('identified_friction_carried')[0].copy();motion.origin=motion.carried.copy()
    c.velocity_feedback.prepare(q[0],vel[0],c.kp,c.kd,float(dt[0]))
    out={key:[] for key in ('p','v','ff','static','dynamic','carried','bias','effective_fc','emergency','saturated','fault')}
    if a.diagnose_reference:
        out.update({key:[] for key in ('filtered_target','native_p','task_accepted','task_rejected','task_decision')})
    for i in range(n):
        if i==0:cmd=c._last_command
        else:
            if b['following'][i-1] and not b['following'][i]:c.enter_hold(q[i])
            elif b['following'][i] and not b['following'][i-1]:c.resume_tracking(q[i])
            cmd=c.step(goals[i],q[i],float(dt[i]),vel[i])
        for key,value in dict(p=cmd.pos,v=cmd.vel,ff=cmd.tau,static=c._fric_static,dynamic=motion.dynamic,
            carried=motion.carried,bias=c.hold_bias,effective_fc=getattr(motion,'effective_coulomb',motion.coulomb),
            emergency=c.limit_guard_emergency,saturated=c.hold_bias_saturated,fault=bool(c.load_support_fault)).items():out[key].append(np.array(value).copy())
        if a.diagnose_reference:
            for key,value in dict(filtered_target=c.shaper.effective_target,
                native_p=getattr(c.shaper,'_offline_native_p',cmd.pos),
                task_accepted=c.shaper.task_accepted,task_rejected=c.shaper.task_rejected,
                task_decision=c.shaper.last_diagnostic.get('task_decision','initial_hold')).items():
                out[key].append(np.array(value).copy())
    out={k:np.array(v) for k,v in out.items()};drive=c.kp*(out['p']-q)+np.clip(c.kd,0,5)*(out['v']-vel)+out['ff']
    report=dict(episode=str(a.episode.resolve()),runtime=str(a.runtime_dir.resolve()),friction_model=fric_info,
        gravity_model=str(a.load_model or meta['continuous_load_support']['model']['path']),hardware_started=False,
        joint_distance_guard=bool(c.shaper.joint_distance_guard),task_path_trial=a.task_path_trial,
        task_path_gain=a.task_path_gain if a.task_path_trial else None,
        task_path_pose_check=a.task_path_pose_check if a.task_path_trial else None,
        task_path_continuation=a.task_path_continuation if a.task_path_trial else None,
        position_vs_recorded_deg_max=float(np.max(abs(np.degrees(out['p']-positions)))),
        ff_vs_recorded_nm_max=float(np.max(abs(out['ff']-b['ff']))),
        position_bound_rows=int(np.any((out['p']<C.ARM_LOWER-1e-8)|(out['p']>C.ARM_UPPER+1e-8),axis=1).sum()),
        maximum_reference_speed_rad_s=np.max(abs(out['v']),axis=0).tolist(),
        maximum_ff_nm=np.max(abs(out['ff']),axis=0).tolist(),estimated_motor_torque_abs_max=np.max(abs(drive),axis=0).tolist(),
        estimated_motor_torque_limit_rows=int(np.any(abs(drive)>c.command_tau_limit+1e-7,axis=1).sum()),
        command_payload_limit_rows=int(np.any(abs(out['ff'])>c.command_tau_limit+1e-7,axis=1).sum()),
        emergency_rows=int(sum(out['emergency'])),saturation_rows=int(sum(out['saturated'])),fault_rows=int(sum(out['fault'])),
        limitations=['Fixed old measured feedback; new force curves do not establish new physical motion.',
         'Initial hold residual is adjusted to preserve the recorded initial force when the gravity model differs.',
         'Initial modal filter history is approximated by settled measured velocity; verify force reproduction.'])
    a.output.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output/'replay_arrays.npz',t=b['t'],**out)
    if a.diagnose_reference:
        import pinocchio as pin
        model=pin.buildModelFromUrdf(str(urdf));data=model.createData()
        frame=model.getFrameId(frame_name)
        def fk(sequence):
            values=[]
            for row in sequence:
                pin.framesForwardKinematics(model,data,np.r_[row,0.,0.]);values.append(data.oMf[frame].translation.copy())
            return np.array(values)
        geometry={'raw_ik':fk(goals),'filtered_ik':fk(out['filtered_target']),
                  'native_reference':fk(out['native_p']),'reference':fk(out['p']),
                  'requested':b['goal'],'actual':b['actual']}
        np.savez_compressed(a.output/'reference_geometry.npz',t=b['t'],following=b['following'],**geometry)
        report['reference_diagnosis']=dict(task_accepted=int(c.shaper.task_accepted),
            task_rejected=int(c.shaper.task_rejected),frame=frame_name,
            geometry_file='reference_geometry.npz',
            limitations='Native reference is a per-tick proposal from the same evolving task-space state, not a separate native-only closed loop.')
    (a.output/'replay_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
