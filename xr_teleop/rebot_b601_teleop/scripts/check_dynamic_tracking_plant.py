#!/usr/bin/env python3
"""Conditional URDF plant comparison. No robot interfaces or device queries.

Recorded goals are exogenous; physical motor motion is simulated. This is a
stress fixture, not identification or prediction of this arm's real motion.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pinocchio as pin
PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts')]
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.inertial_feedforward import InertialFeedforward
from rebot_b601_teleop.continuous_load_test import replace_joint_controller
from rebot_b601_teleop.motion_friction import load_motion_friction
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
from check_continuous_load_hardware import old_controller


def run(goals,periods,mode,inertia_scale,friction_scale):
    models=PACKAGE/'profiles/accepted_20261110_dual_camera/models'
    gravity=GravityFF(models/'nominal_candidate.json',urdf_path=C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
    friction_path=(PACKAGE/'profiles/test_20261111_coordinated_execution/models/execution_friction.json'
                   if mode=='coordinated_execution' else PACKAGE/'profiles/test_20261110_execution_response/models/execution_friction.json'
                   if mode=='execution_response' else models/'friction_candidate_conservative.json')
    friction,_=load_motion_friction(friction_path,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
    response=mode in ('response','response_inertia','execution_response','coordinated_execution')
    amax=[2. if response else 1.5]*3+[1.25]*3
    old=old_controller()
    old.shaper=SynchronizedReferenceShaper([.7]*3+[.6]*3,amax,[100.]*3+[50.]*3,omega=7.5,
        lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',
        target_filter_tau=.02 if response else .04,target_filter_tau_max=.2)
    old.shaper.amax=np.array(amax)
    c=replace_joint_controller(old,gravity,progress_candidate=True,motion_friction=friction,
        tracking_response=mode=='coordinated_execution',coordinated_execution=mode=='coordinated_execution')
    if mode in ('inertia','response_inertia','execution_response','coordinated_execution'):c.inertial_feedforward=InertialFeedforward(gravity.model)
    plant=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH);data=plant.createData();fid=plant.getFrameId('gripper_tcp')
    q=goals[0].copy();velocity=np.zeros(6);c.reset(q)
    for _ in range(400):c.step(q,q,.02,velocity)
    g=pin.computeGeneralizedGravity(plant,data,np.r_[q,0.,0.])[:6].copy()
    c.seed_residual(q,g-c.gravity_support.frame.applied);c.resume_tracking(q)
    kd=np.array([5.]*3+[2.]*3);peak=np.array([27.]*3+[7.]*3)
    fc=friction_scale*np.array([.8,2.39,1.74,.25,.2,.15])
    history=[];max_saturation=0;max_speed=np.zeros(6);max_extra=np.zeros(6)
    for i,(goal,dt) in enumerate(zip(goals,periods)):
        cmd=c.step(goal,q,float(dt),velocity)
        if c.load_support_fault or c.limit_guard_emergency:
            raise AssertionError(f'Conditional plant controller protection at row{i}: {c.load_support_fault}')
        pin.framesForwardKinematics(plant,data,np.r_[q,0.,0.]);actual=data.oMf[fid].translation.copy()
        pin.framesForwardKinematics(plant,data,np.r_[goal,0.,0.]);desired=data.oMf[fid].translation.copy()
        pin.framesForwardKinematics(plant,data,np.r_[cmd.pos,0.,0.]);reference_xyz=data.oMf[fid].translation.copy()
        history.append((q.copy(),cmd.pos.copy(),cmd.vel.copy(),actual,desired,reference_xyz))
        if c.inertial_feedforward is not None:max_extra=np.maximum(max_extra,abs(c.inertial_feedforward.applied))
        h=float(dt)/20
        for _ in range(20):
            q8=np.r_[q,0.,0.];v8=np.r_[velocity,0.,0.]
            mass=inertia_scale*pin.crba(plant,data,q8)[:6,:6].copy()
            g=pin.computeGeneralizedGravity(plant,data,q8)[:6].copy()
            coriolis=inertia_scale*(pin.rnea(plant,data,q8,v8,np.zeros(8))[:6].copy()-g)
            raw=cmd.kp*(cmd.pos-q)+kd*cmd.vel+cmd.tau
            max_saturation+=int(np.any(abs(raw-kd*velocity)>peak))
            raw=np.clip(raw,-peak+kd*velocity,peak+kd*velocity)
            rhs=mass@velocity+h*(raw-g-coriolis)
            candidate=velocity.copy()
            for _ in range(5):
                tangent=np.tanh(candidate/.02)
                error=mass@candidate+h*(kd*candidate+fc*tangent)-rhs
                jac=mass+h*np.diag(kd+fc/.02*(1-tangent*tangent))
                candidate-=np.linalg.solve(jac,error)
            velocity=candidate;q+=velocity*h
            max_speed=np.maximum(max_speed,abs(velocity))
            if not np.isfinite(np.r_[q,velocity]).all():raise AssertionError('Nonfinite plant state')
    q=np.array([r[0] for r in history]);p=np.array([r[1] for r in history]);v=np.array([r[2] for r in history]);actual=np.array([r[3] for r in history]);desired=np.array([r[4] for r in history])
    moving=np.max(abs(v),axis=1)>.05
    dynamic_samples=int(sum(moving))
    if not dynamic_samples:moving=np.ones(len(q),dtype=bool)
    error=abs(goals-q);reference_error=abs(p-q)
    reference_xyz=np.array([r[5] for r in history])
    observed_delta=actual[5:]-actual[:-5];reference_delta=reference_xyz[5:]-reference_xyz[:-5]
    delta_mask=np.linalg.norm(reference_delta,axis=1)>.002
    centered=(p-q)-np.median((p-q)[moving],axis=0)
    direction_dot=np.sum(observed_delta*reference_delta,axis=1)
    final=np.cumsum(periods)>=sum(periods)-1.
    return dict(mode=mode,inertia_scale=inertia_scale,friction_scale=friction_scale,
        dynamic_samples=dynamic_samples,
        action_actual_squared_error=float(np.mean(error[moving]**2)),
        action_actual_p95_deg=np.percentile(np.degrees(error[moving]),95,axis=0).tolist(),
        reference_actual_p95_deg=np.percentile(np.degrees(reference_error[moving]),95,axis=0).tolist(),
        dynamic_reference_error_after_median_bias_p95_deg=np.percentile(np.degrees(abs(centered[moving])),95,axis=0).tolist(),
        tcp_reference_delta_100ms_error_p50_p95_mm=(np.percentile(np.linalg.norm(observed_delta[delta_mask]-reference_delta[delta_mask],axis=1)*1000,[50,95]).tolist() if np.any(delta_mask) else None),
        tcp_reference_delta_opposite_fraction=float(np.mean(direction_dot[delta_mask]<0)) if np.any(delta_mask) else None,
        final_1s_position_ptp_deg=np.degrees(np.ptp(q[final],axis=0)).tolist(),
        tcp_error_p50_p95_max_mm=np.percentile(np.linalg.norm(actual[moving]-desired[moving],axis=1)*1000,[50,95,100]).tolist(),
        max_motor_speed_rad_s=max_speed.tolist(),motor_saturation_steps=max_saturation,
        max_inertial_ff_nm=max_extra.tolist(),
        joint_bound_excess_rad=float(max(0,np.max(C.ARM_LOWER-q),np.max(q-C.ARM_UPPER))))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--trace',type=Path,required=True)
    ap.add_argument('--start-s',type=float,required=True);ap.add_argument('--duration-s',type=float,default=8.)
    ap.add_argument('--inertia-scale',type=float,default=1.);ap.add_argument('--friction-scale',type=float,default=1.)
    ap.add_argument('--modes',nargs='+',default=['baseline','response','inertia','response_inertia'])
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    d=np.load(args.trace);t=(d['ns']-d['ns'][0])/1e9
    selected=(t>=args.start_s)&(t<args.start_s+args.duration_s)
    goals=d['target'][selected];periods=d['dt'][selected]
    results=[]
    for mode in args.modes:
        result=run(goals,periods,mode,args.inertia_scale,args.friction_scale)
        results.append(result);print(json.dumps(result),flush=True)
    report=dict(offline_only=True,robot_accessed=False,physical_motion_predicted=False,
        source_trace=str(args.trace),start_s=args.start_s,duration_s=args.duration_s,results=results,
        assumptions=['Nominal URDF coupled inertia, nominal gravity, ideal internal MIT PD, protocol-clipped Kd, nominal smooth Coulomb friction, 1ms implicit integration.',
          'A supported startup is seeded equally; target input is the same real recorded sequence.',
          'Inertia/friction scales are stress assumptions, not measured motor identification.'])
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
