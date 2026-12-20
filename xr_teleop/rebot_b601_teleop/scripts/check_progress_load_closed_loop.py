#!/usr/bin/env python3
"""Conditional coupled-URDF plant: local residual retention, NOT real-arm proof.

Both variants assume supported startup and an identical correct residual seed.
The point is whether unrelated wrist motion discards that known supporting
torque. Gravity mismatch, a constant1Nm J2 load, and Coulomb friction are fixed
stress assumptions, not identification of this arm or its external contacts.
"""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
import pinocchio as pin

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--deps-dir',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
args=ap.parse_args();sys.path.insert(0,str(args.deps_dir.resolve()))
PACKAGE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
from rebot_b601_teleop.task_space_reference_shaper import TaskSpaceReferenceShaper

model=GravityFF(PACKAGE/'logs/load_support_root_audit/nominal_candidate.json',allow_unvalidated=True)
plant=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH);pdata=plant.createData();fid=plant.getFrameId('gripper_tcp')
start=np.array([.3,-2.4,-2.5,1.1,-.3,-.5]);extra=np.array([0.,1.,0.,0.,0.,0.])
fc=np.array([.8,2.2,1.8,.25,.2,.15]);kd=np.array([5.,5.,5.,2.,2.,2.]);peak=np.array([27.,27.,27.,7.,7.,7.])


def fk(q):
    pin.framesForwardKinematics(plant,pdata,np.r_[q,0.,0.]);return pdata.oMf[fid].translation.copy()


def run(kind,gravity_scale):
    c=ContinuousLoadJointController(model,kp=33,kd=[20,20,20,2,2,2],ki=0,vmax=.6,
        amax=[1.5]*3+[1.25]*3,jmax=[100.]*3+[50.]*3,smooth_velocity_limit=True,
        dynamic_friction_rate=4.,enable_hold_transfer=True,continuous_limit_guard=True,
        joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
        residual_metric='global_pose' if kind=='legacy_residual' else 'joint_load')
    kw=dict(omega=7.5,lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2)
    if kind=='joint_load_and_task':
        c.shaper=TaskSpaceReferenceShaper([.6]*6,[1.5]*3+[1.25]*3,[100.]*3+[50.]*3,
                                         model=plant,frame_name='gripper_tcp',direction_guard=True,**kw)
    else:c.shaper=SynchronizedReferenceShaper([.6]*6,[1.5]*3+[1.25]*3,[100.]*3+[50.]*3,**kw)
    q=start.copy();velocity=np.zeros(6);c.reset(q)
    for _ in range(400):c.step(q,q,.02,velocity)
    g=pin.computeGeneralizedGravity(plant,pdata,np.r_[q,0.,0.])[:6].copy()
    c.seed_residual(q,gravity_scale*g+extra-c.gravity_support.frame.applied)
    history=[];holding=False;anchor=q.copy()
    for i in range(500):
        t=i*.02;stop=(4.<=t<5.) or (7.<=t<8.)
        if stop and not holding:c.enter_hold(q);anchor=q.copy()
        if not stop and holding:c.resume_tracking(q)
        holding=stop
        target=start.copy()
        if .5<=t<=3.5:target[5]+=.3*np.sin(np.pi*(t-.5)/3.)
        if t>=5.5:
            phase=np.clip((t-5.5)/1.5,0,1.) if t<7. else 1.-np.clip((t-8.)/1.5,0,1.)
            target+=phase*np.array([.03,.08,.05,-.03,.02,0.])
        if stop:target=anchor.copy()
        cmd=c.step(target,q,.02,velocity)
        if stop:np.testing.assert_allclose(cmd.vel,0.,atol=1e-10)
        if c.load_support_fault or c.limit_guard_emergency:raise AssertionError('Unexpected controller protection in the conditional fixture')
        history.append(dict(t=t,q=q.copy(),p=cmd.pos.copy(),bias=c.hold_bias.copy(),z=fk(q)[2],target_z=fk(target)[2]))
        for _ in range(20):
            q8=np.r_[q,0.,0.];v8=np.r_[velocity,0.,0.]
            mass=pin.crba(plant,pdata,q8)[:6,:6].copy()
            g=pin.computeGeneralizedGravity(plant,pdata,q8)[:6].copy()
            coriolis=pin.rnea(plant,pdata,q8,v8,np.zeros(8))[:6].copy()-g
            raw=cmd.kp*(cmd.pos-q)+kd*cmd.vel+cmd.tau
            # Motor current saturation is applied before implicit damping.
            raw=np.clip(raw,-peak+kd*velocity,peak+kd*velocity)
            rhs=mass@velocity+.001*(raw-gravity_scale*g-extra-coriolis)
            candidate=velocity.copy()
            for _ in range(5):
                tangent=np.tanh(candidate/.02)
                error=mass@candidate+.001*(kd*candidate+fc*tangent)-rhs
                jac=mass+.001*np.diag(kd+fc/.02*(1-tangent*tangent))
                candidate-=np.linalg.solve(jac,error)
            velocity=candidate;q+=velocity*.001
            if not np.isfinite(np.r_[q,velocity]).all():raise AssertionError('Nonfinite conditional plant')
    wrist=[r for r in history if .5<=r['t']<=3.5]
    z0=fk(start)[2]
    result=dict(kind=kind,true_gravity_scale=gravity_scale,
        wrist_only_max_z_error_mm=float(max(abs(r['z']-z0) for r in wrist)*1000),
        wrist_only_j2_tracking_deg_p95=float(np.percentile([abs(r['p'][1]-r['q'][1]) for r in wrist],95)*180/np.pi),
        all_j2_tracking_deg_p95=float(np.percentile([abs(r['p'][1]-r['q'][1]) for r in history],95)*180/np.pi),
        motor_position_bounds_respected=bool(np.all((q>=C.ARM_LOWER)&(q<=C.ARM_UPPER))))
    return result,history


results=[]
for scale in (.85,1.,1.15):
    for kind in ('legacy_residual','joint_load_only','joint_load_and_task'):
        result,history=run(kind,scale);results.append(result);print(json.dumps(result),flush=True)
    old,new=[x for x in results if x['true_gravity_scale']==scale and x['kind'] in ('legacy_residual','joint_load_only')]
    assert new['wrist_only_max_z_error_mm']<old['wrist_only_max_z_error_mm']
report=dict(results=results,hardware_validated=False,
    assumptions=['Supported startup and the same correct residual seed in both controllers.',
                 'Coupled nominal URDF inertia, smooth Coulomb friction,20ms controller and1ms implicit plant steps.',
                 'True gravity scale0.85/1/1.15 and constant1Nm J2 load are conditional stress assumptions.'],
    limitations=['Not a prediction of measured sag, real braking distance or real motor noise.',
                 'Known residual seed isolates retention; this fixture does not prove autonomous load identification.'])
args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
