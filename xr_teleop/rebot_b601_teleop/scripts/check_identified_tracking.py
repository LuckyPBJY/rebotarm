#!/usr/bin/env python3
"""Conditional own-feedback IK/controller/plant test; never operates hardware.

Recorded relative TCP gestures are reanchored to each mathematical arm at each
engagement. Thus a new IK is not forced to control the old observed trajectory.
Inertia, friction and latency are assumptions, not identified physical truth.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import h5py,numpy as np,pinocchio as pin
import meshcat.transformations as tf


def recorded_ik_settings(live, *, regularization=None, secondary_error_scale=None, secondary_weight=None):
    """Require recorded settings; no historical exploratory defaults."""
    recorded=live['pose_error_ik']
    effective={key:recorded[key] for key in ('regularization','near_regularization','error_scale',
                                           'secondary_weight','secondary_error_scale')}
    if regularization is not None:
        effective['regularization']=regularization;effective['near_regularization']=regularization
    if secondary_error_scale is not None:effective['secondary_error_scale']=secondary_error_scale
    if secondary_weight is not None:effective['secondary_weight']=secondary_weight
    if (not np.isfinite(list(effective.values())).all() or effective['regularization']<=0
            or effective['near_regularization']<effective['regularization'] or effective['error_scale']<=0
            or effective['secondary_weight']<0 or effective['secondary_error_scale']<=0):
        raise ValueError('Invalid recorded/overridden IK configuration')
    return effective,{key:value for key,value in effective.items() if value!=recorded[key]}


def recorded_joint_controller(live,info,lower,upper):
    """Construct from recorded live parameters and static controller metadata."""
    from rebot_b601_teleop.joint_controller import JointController
    vmax=np.asarray(live['shaper_vmax'],float)
    if vmax.shape!=(6,) or not np.all(vmax==vmax[0]):
        raise ValueError('Current replay controller requires recorded uniform six-axis vmax')
    rest=info['integral_rest_gate'];fric=info['friction_ff'];ratio=float(info['integral_limit_ratio'])
    if not 0<ratio<=1:raise ValueError('Invalid recorded integral-limit ratio')
    return JointController(6,kp=live['kp'],kd=live['kd'],ki=live['ki'],vmax=float(vmax[0]),
        omega=live['shaper_omega'],amax=live['shaper_amax'],jmax=live['shaper_jmax'],
        tau_max=np.asarray(live['tau_max'])/ratio,integral_limit_ratio=ratio,
        integral_deadband=live['integral_deadband_rad'],rest_gate_enable=rest['enabled'],
        rest_v=rest['v'],rest_v_cmd=rest['v_cmd'],rest_delay=rest['delay_s'],
        rest_ki_scale=rest['ki_scale'],rest_ramp=rest['ramp_s'],
        friction_comp=live['friction_comp'],friction_fc=live['friction_fc'],
        friction_ke=live['friction_ke'],friction_kv=live['friction_kv'],friction_rate=live['friction_rate'],
        friction_eps_e=fric['eps_e_rad'],friction_eps_v=fric['eps_v_rad_s'],
        dynamic_friction_rate=live['dynamic_friction_rate_nm_s'],smooth_velocity_limit=live['smooth_velocity_limit'],
        enable_hold_transfer=live['hold_transfer'],hold_release_rate=live['hold_release_rate_nm_s'],
        use_shaper=live['use_shaper'],continuous_limit_guard=live['continuous_limit_guard'],
        joint_lower=lower,joint_upper=upper)


def initial_unknown_load(mismatch, kinetic_friction, static_ratio, policy):
    """Choose a conditional disturbance, never infer an identified external load.

    The historical equilibrium construction leaves 80% of assumed stiction to
    support the initial residual. A position spring error can therefore become
    a constant load at every later pose. Keep it as an explicit stress case.
    """
    mismatch=np.asarray(mismatch,float);friction=np.asarray(kinetic_friction,float)
    if (mismatch.shape!=(6,) or friction.shape!=(6,) or
            not np.isfinite(np.r_[mismatch,friction,static_ratio]).all() or
            np.any(friction<0) or static_ratio<=0):
        raise ValueError('Invalid conditional load initialization')
    if policy=='zero':return np.zeros(6)
    if policy=='support_equilibrium':
        available=.8*friction*static_ratio
        return mismatch-np.clip(mismatch,-available,available)
    raise ValueError('Unknown conditional load policy')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('episode','analysis-dir','output','deps-dir'):ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--full-episode',action='store_true',help='Nominal full-episode own-feedback replay of both IK modes.')
    ap.add_argument('--full-stress',action='store_true',help='Full-episode additional0.7/1.3 inertia,1.4 stiction,one-tick delay cases.')
    ap.add_argument('--pose-regularization',type=float,help='Explicit offline override; default is the recorded runtime value.')
    ap.add_argument('--scaled-manipulability-error-scale',type=float)
    ap.add_argument('--ik-secondary-weight',type=float,help='Explicit offline override; zero disables the secondary task.')
    ap.add_argument('--modes',nargs='+',choices=['feedback_task_path_trial','recorded_v4','task_path_trial','task_path_load_slew_trial','load_friction_v5','load_gravity_v5','load_task_v6','load_task_dynamics_trial','load_task_full_trial','load_task_metric_trial','load_dynamics_trial','load_friction_slew_trial','load_boundary_reserve_trial','load_slew_boundary_trial','load_slew_task_trial','load_slew_pose_trial','load_slew_coupled_guard_trial','load_slew_continuation_trial','load_slew_gravity_trial'],default=['recorded_v4','load_friction_v5'])
    ap.add_argument('--friction-model',type=Path,required=True)
    ap.add_argument('--slew-friction-model',type=Path)
    ap.add_argument('--plant-gravity-model',type=Path)
    ap.add_argument('--controller-gravity-model',type=Path)
    ap.add_argument('--coverage',type=float)
    ap.add_argument('--friction-rate',type=float)
    ap.add_argument('--plant-friction-scale',type=float,default=1.)
    ap.add_argument('--events',type=float,nargs='+')
    ap.add_argument('--window-s',type=float,default=.8)
    ap.add_argument('--integral-gain',type=float,help='Explicit offline J2/J3 KI override; never changes runtime profiles.')
    ap.add_argument('--integral-joints',type=int,nargs='+',choices=range(1,7),
                    help='Axes for the explicit integral override; defaults to J2/J3. Requires --integral-gain.')
    ap.add_argument('--input-contract',choices=['relative_tcp','recorded_joint_targets'],default='relative_tcp',
                    help='Complementary matched-input test: identical recorded completed joint targets for all controllers.')
    ap.add_argument('--unknown-load',choices=['support_equilibrium','zero'],default='support_equilibrium',
                    help='Unidentified plant disturbance assumption. Equilibrium is historical; zero is a complementary test.')
    a=ap.parse_args();sys.path[:0]=[str(a.deps_dir.resolve()),str(Path(__file__).resolve().parents[1])]
    if a.coverage is not None and not 0<a.coverage<=1:ap.error('--coverage must be within (0,1]')
    if a.friction_rate is not None and (not np.isfinite(a.friction_rate) or a.friction_rate<=0):ap.error('--friction-rate must be finite and positive')
    if a.integral_gain is not None and (not np.isfinite(a.integral_gain) or not 0<=a.integral_gain<=500):ap.error('Invalid offline integral gain')
    if a.integral_joints is not None and (a.integral_gain is None or len(set(a.integral_joints))!=len(a.integral_joints)):
        ap.error('--integral-joints requires --integral-gain and distinct axes')
    integral_joints=a.integral_joints or [2,3]
    if any(mode in a.modes for mode in ('feedback_task_path_trial','task_path_load_slew_trial','load_friction_slew_trial','load_slew_boundary_trial','load_slew_task_trial','load_slew_pose_trial','load_slew_coupled_guard_trial','load_slew_continuation_trial','load_slew_gravity_trial')) and a.slew_friction_model is None:ap.error('Slew trial requires --slew-friction-model')
    package=Path(__file__).resolve().parents[1]
    # Include every local package dependency, including guard and base classes.
    # This is a source provenance archive, not a standalone Python environment.
    source_paths=sorted((package/'rebot_b601_teleop').rglob('*.py'))
    source_paths += [package/'scripts/audit_pose_error_ik.py',Path(__file__).resolve()]
    source_bytes={str(path.relative_to(package)):path.read_bytes() for path in source_paths}
    source_hashes={name:hashlib.sha256(value).hexdigest() for name,value in source_bytes.items()}
    for name,value in source_bytes.items():
        path=a.output/'source_snapshot'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(value)
    from audit_pose_error_ik import build
    from rebot_b601_teleop import config as C
    from rebot_b601_teleop.gravity_ff import GravityFF
    from rebot_b601_teleop.joint_controller import Command
    from rebot_b601_teleop.continuous_load_support import GravityFrame
    from rebot_b601_teleop.continuous_load_test import replace_joint_controller
    from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
    from rebot_b601_teleop.offline_dynamics import solve_implicit_friction
    from rebot_b601_teleop.offline_coupled_guard import CoupledAccelerationGuard,CoupledGuardInfeasible
    from rebot_b601_teleop.offline_continuation_shaper import ContinuationTaskReferenceShaper
    b=dict(np.load(a.analysis_dir/'analysis_arrays.npz'));tele=dict(np.load(a.analysis_dir/'telemetry_arrays.npz'))
    t=b['t'];following=b['following'];measured=b['q'];reference=b['p'];record_ff=b['ff'];bias=b['bias']
    with h5py.File(a.episode) as f:
        s=f['streams/state'];quat=s['target/ee_quat'][:];goal=s['target/ee_pos'][:]
        live=json.loads(f.attrs['controller_live']);model_path=live['continuous_load_support']['model']['path']
        controller_info=json.loads(f.attrs['controller'])
        urdf_path=Path(f.attrs['urdf_path']);frame_name=str(f.attrs['ee_frame'])
        recorded_urdf_sha=str(f.attrs['urdf_sha256'])
    if hashlib.sha256(urdf_path.read_bytes()).hexdigest()!=recorded_urdf_sha:
        raise ValueError('Recorded URDF fingerprint differs; refusing a silently different replay model')
    recorded_ik=live['pose_error_ik']
    effective_ik,ik_overrides=recorded_ik_settings(live,regularization=a.pose_regularization,
        secondary_error_scale=a.scaled_manipulability_error_scale,secondary_weight=a.ik_secondary_weight)
    shaper_settings=live['supervised_sync_test']
    reference_kwargs=dict(synchronization=shaper_settings['synchronization'],
        target_filter_tau=shaper_settings['target_filter_tau_s'],
        target_filter_tau_max=shaper_settings['target_filter_tau_max_s'],
        filter_velocity_tau=shaper_settings['filter_velocity_tau_s'],
        filter_speed_scale=shaper_settings['filter_speed_scale_rad_s'])
    friction_data=json.loads(a.friction_model.read_text())
    from rebot_b601_teleop.motion_friction import load_motion_friction
    recorded_info=live.get('identified_friction')
    recorded_friction=Path(recorded_info['model']['path']) if recorded_info else None
    if 'recorded_v4' in a.modes and recorded_friction is None:
        ap.error('recorded_v4 requires an episode that actually recorded an identified-friction model')
    physical_gravity=GravityFF(a.plant_gravity_model,urdf_path=urdf_path,allow_unvalidated=True) if a.plant_gravity_model else None
    physical_model=GravityFF(model_path,urdf_path=urdf_path,allow_unvalidated=True).model
    physical_data=physical_model.createData()
    def plant_g(q):
        if physical_gravity is not None:return physical_gravity.torque(q)
        return pin.computeGeneralizedGravity(physical_model,physical_data,np.r_[q,0.,0.])[:6].copy()
    model=GravityFF(model_path,urdf_path=urdf_path,allow_unvalidated=True);plant=model.model;frame=plant.getFrameId(frame_name)
    candidate_gravity=GravityFF(a.controller_gravity_model,urdf_path=urdf_path,allow_unvalidated=True) if a.controller_gravity_model else model
    if any(mode in a.modes for mode in ('load_gravity_v5','load_slew_gravity_trial')) and a.controller_gravity_model is None:ap.error('Gravity trial requires --controller-gravity-model')
    def pose(q,data):
        pin.framesForwardKinematics(plant,data,np.r_[q,0.,0.]);return data.oMf[frame].copy()
    robots={name:build(effective_ik['regularization'],scaled_manipulability=effective_ik['secondary_error_scale'],
        near_regularization=effective_ik['near_regularization'],error_scale=effective_ik['error_scale'],
        secondary_weight=effective_ik['secondary_weight'],urdf_path=urdf_path,frame_name=frame_name) for name in a.modes} if a.input_contract=='relative_tcp' else {}
    recorded_targets=np.array([tele[f'target_exact{j}'] for j in range(1,7)]).T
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
                    r,solver,task,idx=robots.get(mode,(None,None,None,None));pdata=plant.createData()
                    old=recorded_joint_controller(live,controller_info,C.ARM_LOWER,C.ARM_UPPER)
                    old.shaper=SynchronizedReferenceShaper(old.shaper.vmax,old.shaper.amax,old.shaper.jmax,
                        omega=old.shaper.omega,lower=old.joint_lower,upper=old.joint_upper,**reference_kwargs)
                    c=replace_joint_controller(old,candidate_gravity if mode in ('load_gravity_v5','load_slew_gravity_trial') else model,progress_candidate=True)
                    if mode=='load_slew_continuation_trial':
                        c.shaper=ContinuationTaskReferenceShaper(old.shaper.vmax,old.shaper.amax,old.shaper.jmax,
                            omega=old.shaper.omega,lower=old.joint_lower,upper=old.joint_upper,
                            model=model.model,frame_name=frame_name,**reference_kwargs)
                    if mode in ('feedback_task_path_trial','task_path_trial','task_path_load_slew_trial'):
                        from rebot_b601_teleop.offline_task_path_shaper import TaskPathContinuationShaper,FeedbackTaskPathShaper
                        shaper_type=FeedbackTaskPathShaper if mode=='feedback_task_path_trial' else TaskPathContinuationShaper
                        c.shaper=shaper_type(old.shaper.vmax,old.shaper.amax,old.shaper.jmax,
                            omega=old.shaper.omega,lower=old.joint_lower,upper=old.joint_upper,
                            model=model.model,frame_name=frame_name,task_gain=5.,**reference_kwargs)
                    if a.integral_gain is not None:c.ki[np.asarray(integral_joints)-1]=a.integral_gain
                    if mode=='load_slew_coupled_guard_trial':
                        c._continuous_guard=CoupledAccelerationGuard(c.joint_lower,c.joint_upper,
                            c.limit_margin,c.limit_lead_max,c.command_tau_limit)
                        original_prepare=c._prepare_support;guard_data=model.model.createData()
                        def prepare_coupled(q_meas,period,v_meas):
                            original_prepare(q_meas,period,v_meas)
                            q8=np.r_[q_meas,0.,0.];v8=np.r_[v_meas,0.,0.]
                            mass=pin.crba(model.model,guard_data,q8)[:6,:6].copy()
                            gravity=pin.computeGeneralizedGravity(model.model,guard_data,q8)[:6].copy()
                            coriolis=pin.rnea(model.model,guard_data,q8,v8,np.zeros(8))[:6].copy()-gravity
                            c._continuous_guard.prepare(mass,gravity,coriolis,v_meas,period,
                                activation=c.gravity_support.frame.activation)
                        c._prepare_support=prepare_coupled
                    if mode in ('load_boundary_reserve_trial','load_slew_boundary_trial','load_slew_task_trial','load_slew_pose_trial','load_slew_continuation_trial','load_slew_gravity_trial'):c._continuous_guard.inward_reserve=True
                    if not np.array_equal(c.gravity_support.mask,np.asarray(live['gravity_ff_mask'])):
                        raise ValueError('Recorded gravity mask differs from the supported candidate contract')
                    c.shaper.joint_distance_guard=mode not in ('feedback_task_path_trial','task_path_trial','task_path_load_slew_trial','load_task_v6','load_task_dynamics_trial','load_task_full_trial','load_task_metric_trial','load_slew_task_trial','load_slew_pose_trial','load_slew_continuation_trial')
                    c.shaper.pose_progress_guard=mode=='load_slew_pose_trial'
                    if mode in ('load_task_full_trial','load_task_metric_trial'):c.shaper.direction_guard=False
                    if mode=='load_task_metric_trial':c.shaper.characteristic_length=1.
                    if mode in ('load_task_dynamics_trial','load_dynamics_trial'):
                        # Offline-only computed-torque experiment. Feed it into
                        # the existing assembly so physical guards and payload
                        # budgets still see the whole torque. No position gain
                        # changes or state interpolation are involved.
                        original_extra=c._extra_tracking_torque
                        dynamics_data=plant.createData()
                        def dynamics_extra(q_meas,v_ref,v_meas,period):
                            q8=np.r_[q_meas,0.,0.]
                            v8=np.r_[v_meas,0.,0.]
                            a8=np.r_[c.shaper.a,0.,0.]
                            raw=(pin.rnea(plant,dynamics_data,q8,v8,a8)[:6].copy()
                                 -pin.computeGeneralizedGravity(plant,dynamics_data,q8)[:6])
                            value=raw if mode=='load_dynamics_trial' else np.clip(raw,-np.r_[3.,3.,3.,.5,.5,.5],np.r_[3.,3.,3.,.5,.5,.5])
                            return original_extra(q_meas,v_ref,v_meas,period)+value
                        c._extra_tracking_torque=dynamics_extra
                    selected_friction=(recorded_friction if mode in ('recorded_v4','task_path_trial') else
                                       a.slew_friction_model if mode in ('feedback_task_path_trial','task_path_load_slew_trial','load_friction_slew_trial','load_slew_boundary_trial','load_slew_task_trial','load_slew_pose_trial','load_slew_coupled_guard_trial','load_slew_continuation_trial','load_slew_gravity_trial') else a.friction_model)
                    c.motion_friction,_=load_motion_friction(selected_friction,
                        urdf_path,allow_unvalidated=True)
                    if a.coverage is not None and mode!='recorded_v4':c.motion_friction.coverage=a.coverage
                    if a.friction_rate is not None and mode!='recorded_v4':c.motion_friction.rate=a.friction_rate
                    q=measured[lo].copy();v=np.zeros(6);c.reset(reference[lo]);raw=c.gravity_support.validate_pose(q)
                    adjusted_bias=bias[lo]+b['gravity'][lo]-raw
                    c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6));c.seed_residual(q,adjusted_bias)
                    c._fric_static=record_ff[lo]-raw-adjusted_bias
                    if c.motion_friction is not None:
                        for j in range(6):
                            history=np.flatnonzero(abs(tele[f'qvel{j+1}'][:lo])>.03)
                            if len(history):c.motion_friction.last_direction[j]=np.sign(tele[f'qvel{j+1}'][history[-1]])
                        releases=np.flatnonzero(following[:lo]&~following[1:lo+1])
                        if len(releases):
                            k=int(releases[-1]);previous_velocity=np.array([tele[f'qvel{j}'][k] for j in range(1,7)])
                            c.motion_friction.capture(adjusted_bias,b['v'][k],previous_velocity)
                    c._last_command=Command(reference[lo].copy(),np.zeros(6),c.kp.copy(),c.kd.copy(),record_ff[lo].copy())
                    c._holding=True
                    holding=c._holding;was_active=False;snapshots=[(q.copy(),v.copy())]
                    kd=np.clip(c.kd,0.,5.);fc=np.array([1.,2.2,1.8,.25,.2,.15]);peak=c.command_tau_limit.copy()
                    fc_base=np.array(friction_data['coulomb_nm']);fc_base[[0,3,4,5]]=fc[[0,3,4,5]]
                    fc_load=np.array(friction_data.get('load_coefficient',[0.]*6))
                    nominal_g=pin.computeGeneralizedGravity(plant,pdata,np.r_[q,0.,0.])[:6].copy()
                    fc=(fc_base+fc_load*abs(nominal_g))*a.plant_friction_scale
                    gravity=plant_g(q)
                    mismatch=c.kp*(reference[lo]-q)+record_ff[lo]-gravity
                    load=initial_unknown_load(mismatch,fc,static,a.unknown_load)
                    initial_static_halfwidth=fc*static
                    desired=reference[lo].copy();anchor=None;input_anchor=None;input_rotation=None;trace=[];guards=0;saturations=0
                    max_speed=0.;max_payload=0.;max_force=0.;start_z=None;first_press_q=None;solver_faults=0
                    pose_errors=[];action_errors=[];joint_action_errors=[];active_flags=[];actual_bound_rows=0;bound_rows_by_joint=np.zeros(6,dtype=int)
                    strict_bound_rows=0;strict_bound_by_joint=np.zeros(6,dtype=int);substep_bound_events=0
                    current_goal=pose(q,pdata).translation.copy()
                    current_rotation=pose(q,pdata).rotation.copy();orientation_errors=[]
                    maximum_solver_force_residual=0.;maximum_solver_sweeps=0
                    maximum_integral=np.zeros(6);coupled_guard_rows=0;coupled_solver_iterations=0
                    maximum_bound_excess=np.zeros(6)
                    for i in range(lo+1,hi):
                        mq,mv=snapshots[max(0,len(snapshots)-1-delay)];active=bool(following[i])
                        if active and not was_active:
                            c.resume_tracking(mq);holding=False;anchor=pose(mq,pdata)
                            input_anchor=goal[i].copy();input_rotation=tf.quaternion_matrix(quat[i])[:3,:3]
                            desired=mq.copy();current_goal=anchor.translation.copy()
                            current_rotation=anchor.rotation.copy()
                            if start_z is None:first_press_q=q.copy();start_z=pose(q,pdata).translation[2]
                        elif not active and was_active:
                            c.enter_hold(mq);holding=True
                        if active and a.input_contract=='recorded_joint_targets':
                            if not constant or not was_active:
                                desired=recorded_targets[i].copy()
                                current_goal=goal[i].copy();current_rotation=tf.quaternion_matrix(quat[i])[:3,:3]
                        elif active and was_active:
                            target=anchor.homogeneous.copy()
                            if not constant:
                                target[:3,3]+=goal[i]-input_anchor
                                target[:3,:3]=tf.quaternion_matrix(quat[i])[:3,:3]@input_rotation.T@anchor.rotation
                            r.state.q[idx]=desired;r.state.qd[:]=0.;r.state.qdd[:]=0.;r.update_kinematics();task.T_world_frame=target
                            try:solver.solve(True)
                            except RuntimeError:solver_faults+=1;r.state.q[idx]=desired
                            r.update_kinematics();desired=r.state.q[idx].copy()
                            current_goal=target[:3,3].copy()
                            current_rotation=target[:3,:3].copy()
                        if hasattr(c.shaper,'prepare_feedback'):
                            # Controller configuration only; never leak the
                            # simulated plant's hidden friction into control.
                            resistance=np.maximum(c.motion_friction.effective_coulomb,
                                                  c.friction_ke*c.friction_fc)
                            c.shaper.prepare_feedback(mq,c.kp,resistance)
                        try:cmd=c.step(desired,mq,float(tele['reference_dt_exact'][i]),mv)
                        except CoupledGuardInfeasible as error:
                            failure=dict(mode=mode,event_s=event,at_s=float(t[i]),q=mq.tolist(),v=mv.tolist(),
                                inertia_scale=inertia,static_ratio=static,delay_ticks=delay,error=str(error))
                            (a.output/'guard_infeasible.json').write_text(json.dumps(failure,indent=2)+'\n')
                            raise
                        maximum_integral=np.maximum(maximum_integral,abs(c.integ))
                        if isinstance(c._continuous_guard,CoupledAccelerationGuard):
                            coupled_guard_rows+=int(c._continuous_guard.last['active'])
                            coupled_solver_iterations=max(coupled_solver_iterations,c._continuous_guard.last['solver_iterations'])
                        if holding and np.max(abs(cmd.vel))>1e-9:raise AssertionError('Nonzero stop velocity')
                        if c.load_support_fault:raise AssertionError(c.load_support_fault)
                        was_active=active;guards+=int(c.limit_guard_emergency);saturations+=int(c.hold_bias_saturated)
                        steps=max(1,int(np.ceil(tele['reference_dt_exact'][i]/.002)));h=tele['reference_dt_exact'][i]/steps
                        for _ in range(steps):
                            q8=np.r_[q,0.,0.];v8=np.r_[v,0.,0.]
                            M=pin.crba(plant,pdata,q8)[:6,:6].copy()*inertia
                            nominal_g=pin.computeGeneralizedGravity(plant,pdata,q8)[:6].copy()
                            gravity=plant_g(q)
                            coriolis=(pin.rnea(plant,pdata,q8,v8,np.zeros(8))[:6].copy()-nominal_g)*inertia
                            fc=(fc_base+fc_load*abs(nominal_g))*a.plant_friction_scale
                            drive=cmd.kp*(cmd.pos-q)+np.clip(cmd.kd,0.,5.)*(cmd.vel-v)+cmd.tau
                            drive=np.clip(drive,-peak,peak)
                            rhs=M@v+h*(drive+kd*v-gravity-load-coriolis);A=M+h*np.diag(kd);nv=v.copy()
                            threshold=h*fc*np.where(abs(v)<.004,static,1.)
                            solved=solve_implicit_friction(A,rhs,threshold,nv)
                            nv=solved.velocity
                            maximum_solver_force_residual=max(maximum_solver_force_residual,solved.impulse_residual/h)
                            maximum_solver_sweeps=max(maximum_solver_sweeps,solved.sweeps)
                            v=nv;q+=h*v
                            substep_bound_events+=int(np.any((q<c.joint_lower)|(q>c.joint_upper)))
                            maximum_bound_excess=np.maximum(maximum_bound_excess,np.maximum(c.joint_lower-q,q-c.joint_upper))
                            max_speed=max(max_speed,float(np.max(abs(v))));max_force=max(max_force,float(np.max(abs(drive))))
                        snapshots.append((q.copy(),v.copy()));max_payload=max(max_payload,float(np.max(abs(cmd.tau))))
                        actual=pose(q,pdata);refpose=pose(cmd.pos,pdata)
                        orientation_errors.append(np.degrees([
                            np.linalg.norm(pin.log3(actual.rotation.T@current_rotation)),
                            np.linalg.norm(pin.log3(actual.rotation.T@refpose.rotation)),
                            np.linalg.norm(pin.log3(refpose.rotation.T@current_rotation))]))
                        pose_errors.append(float(np.linalg.norm(actual.translation-refpose.translation)*1000))
                        action_errors.append(float(np.linalg.norm(actual.translation-pose(desired,pdata).translation)*1000))
                        joint_action_errors.append(abs(np.degrees(desired-q)))
                        actual_bound_rows+=int(np.any((q<c.joint_lower-.01)|(q>c.joint_upper+.01)))
                        bound_rows_by_joint+=((q<c.joint_lower-.01)|(q>c.joint_upper+.01))
                        strict=(q<c.joint_lower)|(q>c.joint_upper)
                        strict_bound_rows+=int(np.any(strict));strict_bound_by_joint+=strict
                        maximum_bound_excess=np.maximum(maximum_bound_excess,np.maximum(c.joint_lower-q,q-c.joint_upper))
                        trace.append([float(t[i]),float(actual.translation[2]),float(refpose.translation[2]),float(q[2]),float(desired[2]),
                                      float(np.degrees(cmd.pos[1]-q[1])),float(np.degrees(cmd.pos[2]-q[2])),
                                      *actual.translation,*refpose.translation,*current_goal,*q,*cmd.pos,
                                      *v,*cmd.vel,*cmd.tau,*c.limit_guard_correction,*c.motion_friction.dynamic,
                                      *c.motion_friction.carried,*c.hold_bias])
                        active_flags.append(active)
                        if not np.isfinite(np.r_[q,v]).all() or np.max(abs(v))>8:raise AssertionError('Conditional plant diverged')
                    trace=np.array(trace);window=(trace[:,0]>=event)&(trace[:,0]<=event+.5)
                    active_flags=np.asarray(active_flags);wrong_reference=[];wrong_actual=[]
                    first_active=np.flatnonzero(active_flags)
                    first_window=np.zeros(len(trace),bool)
                    if len(first_active):
                        first=int(first_active[0]);inactive=np.flatnonzero(~active_flags[first:])
                        stop=first+int(inactive[0]) if len(inactive) else len(trace)
                        first_window[first:stop]=True
                    for k in range(len(trace)):
                        end=int(np.searchsorted(trace[:,0],trace[k,0]+.2))
                        if end>=len(trace) or not np.all(active_flags[k:end+1]):continue
                        up=trace[end,15]-trace[k,15]
                        if up>.005:
                            if trace[end,2]-trace[k,2]<-.003:wrong_reference.append(float(trace[k,2]-trace[end,2])*1000)
                            if trace[end,1]-trace[k,1]<-.003:wrong_actual.append(float(trace[k,1]-trace[end,1])*1000)
                    down=float(max(0,start_z-np.min(trace[window,1]))*1000) if start_z is not None else 0.
                    result=dict(event_s=event,mode=mode,constant_gesture=constant,inertia_scale=inertia,static_ratio=static,
                        controller_gravity_model=str(a.controller_gravity_model if mode in ('load_gravity_v5','load_slew_gravity_trial') else model_path),
                        unknown_load_policy=a.unknown_load,constant_unknown_load_nm=load.tolist(),
                        initial_support_mismatch_nm=mismatch.tolist(),
                        initial_static_friction_halfwidth_nm=initial_static_halfwidth.tolist(),
                        task_reference_settings=dict(task_gain=c.shaper.task_gain,characteristic_length=c.shaper.characteristic_length,
                            direction_guard=c.shaper.direction_guard,joint_distance_guard=c.shaper.joint_distance_guard,
                            pose_progress_guard=c.shaper.pose_progress_guard),
                        continuation_cost=getattr(c.shaper,'cost_statistics',None),
                        friction_rate_policy=c.motion_friction.rate_policy,
                        guard_inward_reserve=c._continuous_guard.inward_reserve,
                        coupled_guard_rows=coupled_guard_rows,coupled_solver_iterations_max=coupled_solver_iterations,
                        effective_integral_gain=c.ki.tolist(),maximum_integral_nm=maximum_integral.tolist(),
                        dynamics_feedforward=('full_nominal_M_aref_plus_C' if mode=='load_dynamics_trial' else
                                              'bounded_nominal_M_aref_plus_C' if mode=='load_task_dynamics_trial' else 'none'),
                        delay_ticks=delay,down_first_half_second_mm=None if a.full_episode else down,guard_rows=guards,saturation_rows=saturations,
                        maximum_speed_rad_s=max_speed,maximum_motor_torque_nm=max_force,maximum_payload_nm=max_payload,
                        solver_failures=solver_faults,actual_bound_rows_over0p01rad=actual_bound_rows,
                        maximum_implicit_force_residual_nm=maximum_solver_force_residual,
                        maximum_implicit_solver_sweeps=maximum_solver_sweeps,
                        actual_bound_rows_by_joint=bound_rows_by_joint.tolist(),
                        actual_bound_rows_strict=strict_bound_rows,actual_bound_rows_strict_by_joint=strict_bound_by_joint.tolist(),
                        actual_substep_bound_events=substep_bound_events,
                        actual_bound_excess_deg_max=np.degrees(maximum_bound_excess).tolist(),
                        reference_joint_error_deg_p95_max=np.percentile(abs(trace[:,5:7]),[95,100],axis=0).tolist(),
                        reference_error_active_mm_p50_p95_max=np.percentile(np.asarray(pose_errors)[active_flags],[50,95,100]).tolist() if np.any(active_flags) else None,
                        action_error_active_mm_p50_p95_max=np.percentile(np.asarray(action_errors)[active_flags],[50,95,100]).tolist() if np.any(active_flags) else None,
                        joint_action_error_active_deg_p95_max=np.percentile(np.asarray(joint_action_errors)[active_flags],[95,100],axis=0).tolist() if np.any(active_flags) else None,
                        requested_error_active_mm_p50_p95_max=np.percentile(np.linalg.norm(trace[active_flags,7:10]-trace[active_flags,13:16],axis=1)*1000,[50,95,100]).tolist() if np.any(active_flags) else None,
                        initial_engagement_reference_error_mm_p50_p95_max=np.percentile(np.asarray(pose_errors)[first_window],[50,95,100]).tolist() if np.any(first_window) else None,
                        initial_engagement_requested_error_mm_p50_p95_max=np.percentile(np.linalg.norm(trace[first_window,7:10]-trace[first_window,13:16],axis=1)*1000,[50,95,100]).tolist() if np.any(first_window) else None,
                        reference_goal_error_active_mm_p50_p95_max=np.percentile(np.linalg.norm(trace[active_flags,10:13]-trace[active_flags,13:16],axis=1)*1000,[50,95,100]).tolist() if np.any(active_flags) else None,
                        orientation_error_active_deg_p50_p95_max=np.percentile(np.asarray(orientation_errors)[active_flags],[50,95,100],axis=0).tolist() if np.any(active_flags) else None,
                        overlapping_target_up_reference_down_windows=len(wrong_reference),maximum_reference_down_in_up_window_mm=max(wrong_reference,default=0.),
                        overlapping_target_up_actual_down_windows=len(wrong_actual),maximum_actual_down_in_up_window_mm=max(wrong_actual,default=0.),
                        reference_error_mm_p50_p95_max=np.percentile(pose_errors,[50,95,100]).tolist())
                    results.append(result);print(json.dumps(result),flush=True)
                    details[f'{event}_{mode}_{constant}_{inertia}']=trace
                    details[f'{event}_{mode}_{constant}_{inertia}_active']=active_flags
                    details[f'{event}_{mode}_{constant}_{inertia}_orientation_errors']=np.asarray(orientation_errors)
    a.output.mkdir(exist_ok=True,parents=True)
    report=dict(results=results,hardware_started=False,hardware_validated=False,full_episode=a.full_episode,
        source_sha256=source_hashes,friction_model_sha256=hashlib.sha256(a.friction_model.read_bytes()).hexdigest(),
        pose_regularization=effective_ik['regularization'],
        scaled_manipulability_error_scale=effective_ik['secondary_error_scale'] if effective_ik['secondary_weight'] else None,
        recorded_ik=recorded_ik,effective_ik=effective_ik,ik_overrides=ik_overrides,
        recorded_ik_settings_used=not bool(ik_overrides) and a.input_contract=='relative_tcp',
        ik_solver_used=a.input_contract=='relative_tcp',input_contract=a.input_contract,
        urdf_sha256=recorded_urdf_sha,ee_frame=frame_name,
        recorded_control_settings_used=a.integral_gain is None,
        control_overrides={} if a.integral_gain is None else {'integral_axes':integral_joints,'integral_gain':a.integral_gain},
        source_snapshot_kind='all_local_package_python_plus_replay_and_ik_builder',
        initialization=dict(position='recorded_measured_pose',velocity='zero_assumed_equilibrium',
                            observed_velocity_used=False,constant_unknown_load=a.unknown_load,
                            load_identified_from_data=False),
        implicit_solver=dict(kind='SPD_l1_coordinate_active_orthant_KKT_verified',tolerance_impulse=1e-11,max_sweeps=256),
        orientation_error_columns=['actual_to_requested_deg','actual_to_reference_deg','reference_to_requested_deg'],
        reference_settings=reference_kwargs,plant_friction_scale=a.plant_friction_scale,
        friction_model=str(a.friction_model),plant_gravity_model=str(a.plant_gravity_model),coverage=a.coverage,friction_rate=a.friction_rate,
        slew_friction_model=str(a.slew_friction_model),
        slew_friction_model_sha256=hashlib.sha256(a.slew_friction_model.read_bytes()).hexdigest() if a.slew_friction_model else None,
        controller_gravity_model=str(a.controller_gravity_model),
        controller_gravity_model_sha256=hashlib.sha256(a.controller_gravity_model.read_bytes()).hexdigest() if a.controller_gravity_model else None,
        plant_gravity_model_sha256=hashlib.sha256(a.plant_gravity_model.read_bytes()).hexdigest() if a.plant_gravity_model else None,
        recorded_gravity_model_sha256=hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
        trace_columns=['t','actual_z','reference_z','q3','ik3','error_j2_deg','error_j3_deg',
                       'actual_x','actual_y','actual_z_duplicate','reference_x','reference_y','reference_z_duplicate',
                       'goal_x','goal_y','goal_z',*[f'q{j}' for j in range(1,7)],*[f'p{j}' for j in range(1,7)],
                       *[f'{field}{j}' for field in ('v','vcmd','tau_ff','guard','dynamic_friction','carried_friction','hold_bias') for j in range(1,7)]],
        assumptions=[('Each arm uses its own simulated feedback, relative pose anchors and IK history.' if a.input_contract=='relative_tcp' else
                      'Every arm receives the same recorded completed joint targets and recorded explicit stop events; no new IK is solved.'),
                     'Nominal coupled inertia scaled0.7/1/1.3; identified load-dependent Coulomb term, assumed static ratio and0/1 tick delay.',
                     ('One unmeasured constant disturbance constructed from initial support mismatch; a stress assumption, not an identified load.'
                      if a.unknown_load=='support_equilibrium' else
                      'No additional unknown load is assumed; any initial force mismatch is allowed to accelerate the plant.')],
        limitations=['Inertia, stiction, delay and unknown load are not fully identified; this is not a real millimeter prediction.',
                     'Initial physical velocity is assumed zero, not replayed from the moving recording.',
                     'Relative targets reanchor to each controller feedback; long-run Cartesian tasks can therefore differ.',
                     'Stored control-cadence TCP goals approximate the unrecorded IK/XR update schedule.'])
    (a.output/'closed_loop_report.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(a.output/'closed_loop_arrays.npz',**details)


if __name__=='__main__':main()
