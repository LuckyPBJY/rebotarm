#!/usr/bin/env python3
"""Conditional own-feedback IK/controller/plant test; never operates hardware.

Recorded relative TCP gestures are reanchored to each mathematical arm at each
engagement. Thus a new IK is not forced to control the old observed trajectory.
Inertia, friction and latency are assumptions, not identified physical truth.
"""
import argparse,json,sys
from pathlib import Path
import h5py,numpy as np,pinocchio as pin
import meshcat.transformations as tf


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('episode','analysis-dir','output','deps-dir'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--full-episode',action='store_true',help='Nominal full-episode own-feedback replay of both IK modes.')
    ap.add_argument('--full-stress',action='store_true',help='Full-episode additional0.7/1.3 inertia,1.4 stiction,one-tick delay cases.')
    ap.add_argument('--pose-regularization',type=float,default=.02)
    ap.add_argument('--scaled-manipulability-error-scale',type=float)
    ap.add_argument('--modes',nargs='+',choices=['legacy','pose_error','friction_candidate','friction_only'],default=['legacy','pose_error'])
    ap.add_argument('--friction-model',type=Path)
    ap.add_argument('--coverage',type=float)
    ap.add_argument('--friction-rate',type=float)
    ap.add_argument('--plant-friction-scale',type=float,default=1.)
    ap.add_argument('--events',type=float,nargs='+')
    ap.add_argument('--window-s',type=float,default=.8)
    a=ap.parse_args();sys.path[:0]=[str(a.deps_dir.resolve()),str(Path(__file__).resolve().parents[1])]
    from audit_pose_error_ik import build
    from check_continuous_load_hardware import old_controller
    from rebot_b601_teleop.gravity_ff import GravityFF
    from rebot_b601_teleop.joint_controller import Command
    from rebot_b601_teleop.continuous_load_support import GravityFrame
    from rebot_b601_teleop.continuous_load_test import replace_joint_controller
    from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
    b=np.load(a.analysis_dir/'analysis_arrays.npz');tele=np.load(a.analysis_dir/'telemetry_arrays.npz')
    t=b['t'];following=b['following'];measured=b['q'];reference=b['p'];record_ff=b['ff'];bias=b['bias']
    with h5py.File(a.episode) as f:
        s=f['streams/state'];quat=s['target/ee_quat'][:];goal=s['target/ee_pos'][:]
        live=json.loads(f.attrs['controller_live']);model_path=live['continuous_load_support']['model']['path']
    shaper_settings=live['supervised_sync_test']
    reference_kwargs=dict(synchronization=shaper_settings['synchronization'],
        target_filter_tau=shaper_settings['target_filter_tau_s'],
        target_filter_tau_max=shaper_settings['target_filter_tau_max_s'])
    friction_data=json.loads(a.friction_model.read_text()) if a.friction_model else None
    if any(x.startswith('friction_') for x in a.modes) and friction_data is None:ap.error('Friction candidates require --friction-model')
    model=GravityFF(model_path,allow_unvalidated=True);plant=model.model;frame=plant.getFrameId('gripper_tcp')
    def pose(q,data):
        pin.framesForwardKinematics(plant,data,np.r_[q,0.,0.]);return data.oMf[frame].copy()
    robots={name:build(None if name=='legacy' else a.pose_regularization,
        scaled_manipulability=None if name=='legacy' else a.scaled_manipulability_error_scale) for name in a.modes}
    results=[];details={}
    first_press=int(np.flatnonzero(following&~np.r_[False,following[:-1]])[0])
    events=(float(t[first_press]),) if a.full_episode else (a.events or (26.396718277,221.836606964,249.996986731,179.876871131))
    for event in events:
        press=int(np.argmin(abs(t-event)));prior=np.flatnonzero((t>=event-.4)&(t<event-.04)&~following)
        if not len(prior):raise ValueError('No preceding hold for conditional initialization')
        lo=int(prior[-1]);hi=min(len(t),int(np.searchsorted(t,event+a.window_s)))
        if a.full_episode:lo=0;hi=len(t)
        for constant in ((False,) if a.full_episode else (False,True)):
            conditions=((.7,1.4,1),(1.3,1.4,1)) if a.full_stress else (((1.,1.,0),) if a.full_episode else ((1.,1.,0),(.7,1.4,1),(1.3,1.4,1)))
            for inertia,static,delay in conditions:
                for mode in a.modes:
                    r,solver,task,idx=robots[mode];pdata=plant.createData()
                    old=old_controller();old.shaper=SynchronizedReferenceShaper(old.shaper.vmax,old.shaper.amax,old.shaper.jmax,
                        omega=old.shaper.omega,lower=old.joint_lower,upper=old.joint_upper,**reference_kwargs)
                    c=replace_joint_controller(old,model,progress_candidate=True)
                    if mode.startswith('friction_'):
                        from rebot_b601_teleop.motion_friction import MotionFriction
                        c.motion_friction=MotionFriction(friction_data['coulomb_nm'],
                            coverage=friction_data['coverage'] if a.coverage is None else a.coverage,
                            rate=friction_data['rate_nm_s'] if a.friction_rate is None else a.friction_rate,
                            transfer_rate=friction_data['transfer_rate_nm_s'],eps_v=friction_data['eps_v'],
                            transfer_enabled=mode=='friction_candidate')
                    q=measured[lo].copy();v=np.zeros(6);c.reset(reference[lo]);raw=c.gravity_support.validate_pose(q)
                    c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6));c.seed_residual(q,bias[lo])
                    c._fric_static=record_ff[lo]-raw-bias[lo]
                    if mode.startswith('friction_'):
                        for j in range(6):
                            history=np.flatnonzero(abs(tele[f'qvel{j+1}'][:lo])>.03)
                            if len(history):c.motion_friction.last_direction[j]=np.sign(tele[f'qvel{j+1}'][history[-1]])
                        releases=np.flatnonzero(following[:lo]&~following[1:lo+1])
                        if len(releases):
                            k=int(releases[-1]);previous_velocity=np.array([tele[f'qvel{j}'][k] for j in range(1,7)])
                            c.motion_friction.capture(bias[lo],b['v'][k],previous_velocity)
                    c._last_command=Command(reference[lo].copy(),np.zeros(6),c.kp.copy(),c.kd.copy(),record_ff[lo].copy())
                    c._holding=(not a.full_episode or mode.startswith('friction_'))
                    holding=c._holding;was_active=False;snapshots=[(q.copy(),v.copy())]
                    kd=np.array([5.,5.,5.,2.,2.,2.]);fc=np.array([1.,2.2,1.8,.25,.2,.15]);peak=np.array([27,27,27,7,7,7])
                    if friction_data is not None:fc[1:3]=np.array(friction_data['coulomb_nm'])[1:3]
                    fc*=a.plant_friction_scale
                    gravity=pin.computeGeneralizedGravity(plant,pdata,np.r_[q,0.,0.])[:6].copy()
                    mismatch=33*(reference[lo]-q)+record_ff[lo]-gravity
                    load=mismatch-np.clip(mismatch,-.8*fc*static,.8*fc*static)
                    desired=reference[lo].copy();anchor=None;input_anchor=None;input_rotation=None;trace=[];guards=0;saturations=0
                    max_speed=0.;max_payload=0.;max_force=0.;start_z=None;first_press_q=None;solver_faults=0
                    pose_errors=[];actual_bound_rows=0;bound_rows_by_joint=np.zeros(6,dtype=int)
                    maximum_bound_excess=np.zeros(6)
                    for i in range(lo+1,hi):
                        mq,mv=snapshots[max(0,len(snapshots)-1-delay)];active=bool(following[i])
                        if active and not was_active:
                            c.resume_tracking(mq);holding=False;anchor=pose(mq,pdata)
                            input_anchor=goal[i].copy();input_rotation=tf.quaternion_matrix(quat[i])[:3,:3]
                            desired=mq.copy();first_press_q=q.copy();start_z=pose(q,pdata).translation[2]
                        elif not active and was_active:
                            c.enter_hold(mq);holding=True
                        if active and was_active:
                            target=anchor.homogeneous.copy()
                            if not constant:
                                target[:3,3]+=goal[i]-input_anchor
                                target[:3,:3]=tf.quaternion_matrix(quat[i])[:3,:3]@input_rotation.T@anchor.rotation
                            r.state.q[idx]=desired;r.state.qd[:]=0.;r.state.qdd[:]=0.;r.update_kinematics();task.T_world_frame=target
                            try:solver.solve(True)
                            except RuntimeError:solver_faults+=1;r.state.q[idx]=desired
                            r.update_kinematics();desired=r.state.q[idx].copy()
                        cmd=c.step(desired,mq,float(tele['reference_dt_exact'][i]),mv)
                        if holding and np.max(abs(cmd.vel))>1e-9:raise AssertionError('Nonzero stop velocity')
                        if c.load_support_fault:raise AssertionError(c.load_support_fault)
                        was_active=active;guards+=int(c.limit_guard_emergency);saturations+=int(c.hold_bias_saturated)
                        steps=max(1,int(np.ceil(tele['reference_dt_exact'][i]/.002)));h=tele['reference_dt_exact'][i]/steps
                        for _ in range(steps):
                            q8=np.r_[q,0.,0.];v8=np.r_[v,0.,0.]
                            M=pin.crba(plant,pdata,q8)[:6,:6].copy()*inertia
                            gravity=pin.computeGeneralizedGravity(plant,pdata,q8)[:6].copy()
                            coriolis=(pin.rnea(plant,pdata,q8,v8,np.zeros(8))[:6].copy()-gravity)*inertia
                            drive=33*(cmd.pos-q)+kd*(cmd.vel-v)+cmd.tau
                            drive=np.clip(drive,-peak,peak)
                            rhs=M@v+h*(drive+kd*v-gravity-load-coriolis);A=M+h*np.diag(kd);nv=v.copy()
                            threshold=h*fc*np.where(abs(v)<.004,static,1.)
                            for _ in range(8):
                                for j in range(6):
                                    residual=rhs[j]-A[j]@nv+A[j,j]*nv[j]
                                    nv[j]=np.sign(residual)*max(abs(residual)-threshold[j],0.)/A[j,j]
                            v=nv;q+=h*v
                            max_speed=max(max_speed,float(np.max(abs(v))));max_force=max(max_force,float(np.max(abs(drive))))
                        snapshots.append((q.copy(),v.copy()));max_payload=max(max_payload,float(np.max(abs(cmd.tau))))
                        actual=pose(q,pdata);refpose=pose(cmd.pos,pdata)
                        pose_errors.append(float(np.linalg.norm(actual.translation-refpose.translation)*1000))
                        actual_bound_rows+=int(np.any((q<c.joint_lower-.01)|(q>c.joint_upper+.01)))
                        bound_rows_by_joint+=((q<c.joint_lower-.01)|(q>c.joint_upper+.01))
                        maximum_bound_excess=np.maximum(maximum_bound_excess,np.maximum(c.joint_lower-q,q-c.joint_upper))
                        trace.append([float(t[i]),float(actual.translation[2]),float(refpose.translation[2]),float(q[2]),float(desired[2]),
                                      float(np.degrees(cmd.pos[1]-q[1])),float(np.degrees(cmd.pos[2]-q[2]))])
                        if not np.isfinite(np.r_[q,v]).all() or np.max(abs(v))>8:raise AssertionError('Conditional plant diverged')
                    trace=np.array(trace);window=(trace[:,0]>=event)&(trace[:,0]<=event+.5)
                    down=float(max(0,start_z-np.min(trace[window,1]))*1000) if start_z is not None else 0.
                    result=dict(event_s=event,mode=mode,constant_gesture=constant,inertia_scale=inertia,static_ratio=static,
                        delay_ticks=delay,down_first_half_second_mm=None if a.full_episode else down,guard_rows=guards,saturation_rows=saturations,
                        maximum_speed_rad_s=max_speed,maximum_motor_torque_nm=max_force,maximum_payload_nm=max_payload,
                        solver_failures=solver_faults,actual_bound_rows_over0p01rad=actual_bound_rows,
                        actual_bound_rows_by_joint=bound_rows_by_joint.tolist(),
                        actual_bound_excess_deg_max=np.degrees(maximum_bound_excess).tolist(),
                        reference_joint_error_deg_p95_max=np.percentile(abs(trace[:,-2:]),[95,100],axis=0).tolist(),
                        reference_error_mm_p50_p95_max=np.percentile(pose_errors,[50,95,100]).tolist())
                    results.append(result);print(json.dumps(result),flush=True)
                    details[f'{event}_{mode}_{constant}_{inertia}']=trace
    a.output.mkdir(exist_ok=True,parents=True)
    report=dict(results=results,hardware_started=False,hardware_validated=False,full_episode=a.full_episode,
        pose_regularization=a.pose_regularization,scaled_manipulability_error_scale=a.scaled_manipulability_error_scale,
        reference_settings=reference_kwargs,plant_friction_scale=a.plant_friction_scale,
        friction_model=str(a.friction_model),coverage=a.coverage,friction_rate=a.friction_rate,
        assumptions=['Each arm uses its own simulated feedback, relative pose anchors and IK history.',
                     'Nominal coupled inertia scaled0.7/1/1.3; assumed static/Coulomb friction and0/1 tick sensor delay.',
                     'One constant unmodeled load initialized identically for both modes to match original static support.'],
        limitations=['This is not a physically identified plant or a prediction of real millimeter sag.',
                     'Stored control-cadence TCP goals approximate the unrecorded IK/XR update schedule.'])
    (a.output/'closed_loop_report.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(a.output/'closed_loop_arrays.npz',**details)


if __name__=='__main__':main()
