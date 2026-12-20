#!/usr/bin/env python3
"""Conditional free-plant replay of recorded targets, NOT a sag prediction.

Each controller receives its own simulated feedback, never the old measured
trajectory after initialization. Initial support and a constant unknown load
are matched for both variants. Inertia, stiction and delay are stress inputs.
"""
import argparse,csv,json,sys
from pathlib import Path
import h5py,numpy as np,pinocchio as pin

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--episode',required=True,type=Path);ap.add_argument('--telemetry',required=True,type=Path)
ap.add_argument('--deps-dir',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
ap.add_argument('--modes',nargs='+',choices=['recorded_v1','tracking_v2','modal_only','reference_only','reference_gated_v2','reference_gated_strong'])
args=ap.parse_args();sys.path.insert(0,str(args.deps_dir.resolve()))
PACKAGE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.joint_controller import Command
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController,GravityFrame
from rebot_b601_teleop.task_space_reference_shaper import TaskSpaceReferenceShaper
from rebot_b601_teleop.modal_velocity_feedback import ModalVelocityFeedback

with h5py.File(args.episode) as f:
    s=f['streams/state'];ns=s['t_mono_ns'][:];t=(ns-int(f.attrs['start_mono_ns']))/1e9
    q=s['obs/qpos'][:,:6].astype(float);velocity=s['obs/qvel'][:,:6].astype(float);seq=s['feedback_sequence'][:]
    meta=json.loads(f.attrs['controller_live']);record_ff=s['cmd/tau_ff'][:].astype(float)
with args.telemetry.open() as f:rows=list(csv.DictReader(line for line in f if not line.startswith('#')))
stamps=np.array([int(r['t_mono_ns']) for r in rows]);first=int(np.searchsorted(stamps,ns[0]));allq=np.array([[float(r[f'qm{i}']) for i in range(1,7)] for r in rows]);choices=[]
for shift in range(-4,5):
    ix=(seq-seq[0]+first+shift).astype(int)
    if ix[0]>=0 and ix[-1]<len(rows):choices.append((np.max(abs(allq[ix]-q)),ix))
error,ix=min(choices,key=lambda x:x[0]);assert error<1e-4
dt=np.array([float(rows[i]['reference_dt_exact']) for i in ix])
targets=np.array([[float(rows[i][f'target_exact{j}']) for j in range(1,7)] for i in ix])
ref=np.array([[float(rows[i][f'reference_p_exact{j}']) for j in range(1,7)] for i in ix])
refv=np.array([[float(rows[i][f'reference_v_exact{j}']) for j in range(1,7)] for i in ix])
refa=np.array([[float(rows[i][f'reference_a_exact{j}']) for j in range(1,7)] for i in ix])
bias=np.array([[float(rows[i][f'hold_bias{j}']) for j in range(1,7)] for i in ix])
following=np.array([bool(int(rows[i]['following'])) for i in ix])
gmodel=GravityFF(meta['continuous_load_support']['model']['path'],allow_unvalidated=True)
plant=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH);data=plant.createData();frame=plant.getFrameId('gripper_tcp')
fc=np.array([1.,2.2,1.8,.25,.2,.15]);kd=np.array([5.,5.,5.,2.,2.,2.]);peak=np.array([27.,27.,27.,7.,7.,7.])


def fk(pos):
    pin.framesForwardKinematics(plant,data,np.r_[pos,0.,0.]);return data.oMf[frame].translation.copy()


def run(lo,hi,mode,inertia_scale,static_ratio,delay,gravity_scale=1.):
    feedback=(ModalVelocityFeedback(gmodel.model,gain_cap=10. if mode=='reference_gated_strong' else 5.)
              if mode in ('tracking_v2','modal_only','reference_gated_v2','reference_gated_strong') else None)
    c=ContinuousLoadJointController(gmodel,kp=33,kd=meta['kd'],ki=0,vmax=.6,
        amax=meta['shaper_amax'],jmax=meta['shaper_jmax'],omega=meta['shaper_omega'],
        dynamic_friction_rate=4.,smooth_velocity_limit=True,enable_hold_transfer=True,continuous_limit_guard=True,
        joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
        residual_metric=('reference_gated_joint_load' if mode in ('reference_gated_v2','reference_gated_strong') else
                         'commanded_joint_load' if mode in ('tracking_v2','reference_only') else 'joint_load'),velocity_feedback=feedback)
    c.shaper=TaskSpaceReferenceShaper(meta['shaper_vmax'],meta['shaper_amax'],meta['shaper_jmax'],
        omega=meta['shaper_omega'],lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',
        target_filter_tau=.04,target_filter_tau_max=.2,model=gmodel.model,frame_name='gripper_tcp',direction_guard=True)
    actual=q[lo].copy();vel=velocity[lo].copy();c.reset(ref[lo]);c.shaper.reset(ref[lo],v=refv[lo],a=refa[lo])
    raw=c.gravity_support.validate_pose(actual);c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6))
    c.seed_residual(actual,bias[lo]);c._fric_static=record_ff[lo]-raw-bias[lo]
    c._last_command=Command(ref[lo].copy(),np.zeros(6),c.kp.copy(),c.kd.copy(),record_ff[lo].copy());c._holding=True
    holding=True;snapshots=[(actual.copy(),vel.copy())];initial_g=pin.computeGeneralizedGravity(plant,data,np.r_[actual,0,0])[:6].copy()
    initial_drive=33*(ref[lo]-actual)-kd*vel+record_ff[lo]
    mismatch=initial_drive-gravity_scale*initial_g
    load=mismatch-np.clip(mismatch,-.8*fc*static_ratio,.8*fc*static_ratio)
    history=[];max_velocity=0.;max_force=0.;emergency=0
    for i in range(lo+1,hi):
        measured,mv=snapshots[max(0,len(snapshots)-1-delay)]
        stop=not following[i]
        if stop and not holding:c.enter_hold(measured)
        elif not stop and holding:c.resume_tracking(measured)
        holding=stop
        cmd=c.step(targets[i],measured,float(dt[i]),mv)
        if stop:np.testing.assert_allclose(cmd.vel,0.,atol=1e-10)
        if c.load_support_fault:raise AssertionError(c.load_support_fault)
        emergency+=int(c.limit_guard_emergency)
        command_xyz=fk(cmd.pos);actual_xyz=fk(actual)
        history.append(dict(t=float(t[i]),position_error_mm=float(np.linalg.norm(command_xyz-actual_xyz)*1000),
                            below_reference_mm=float((command_xyz[2]-actual_xyz[2])*1000),
                            requested_error_mm=float(np.linalg.norm(fk(targets[i])-actual_xyz)*1000)))
        steps=max(1,int(np.ceil(dt[i]/.001)));h=dt[i]/steps
        for _ in range(steps):
            q8=np.r_[actual,0.,0.];v8=np.r_[vel,0.,0.]
            mass=pin.crba(plant,data,q8)[:6,:6].copy()*inertia_scale
            gravity=pin.computeGeneralizedGravity(plant,data,q8)[:6].copy()
            coriolis=(pin.rnea(plant,data,q8,v8,np.zeros(8))[:6].copy()-gravity)*inertia_scale
            force=33*(cmd.pos-actual)+kd*cmd.vel+cmd.tau
            force=np.clip(force-kd*vel,-peak,peak)+kd*vel
            rhs=mass@vel+h*(force-gravity_scale*gravity-load-coriolis)
            A=mass+h*np.diag(kd);next_v=vel.copy()
            # Implicit set-valued friction: exact static support below the
            # breakaway threshold, with lower Coulomb friction while moving.
            threshold=h*fc*np.where(abs(vel)<.004,static_ratio,1.)
            for _ in range(8):
                for j in range(6):
                    r=rhs[j]-A[j]@next_v+A[j,j]*next_v[j]
                    next_v[j]=np.sign(r)*max(abs(r)-threshold[j],0.)/A[j,j]
            vel=next_v;actual+=h*vel
            max_velocity=max(max_velocity,float(np.max(abs(vel))))
            max_force=max(max_force,float(np.max(abs(force-kd*vel))))
        snapshots.append((actual.copy(),vel.copy()))
        if not np.isfinite(np.r_[actual,vel]).all() or np.max(abs(vel))>8:
            raise AssertionError('Unstable conditional plant')
    errors=np.array([x['position_error_mm'] for x in history]);sag=np.array([x['below_reference_mm'] for x in history])
    return dict(mode=mode,start_s=float(t[lo]),end_s=float(t[hi-1]),
        inertia_scale=inertia_scale,static_friction_ratio=static_ratio,feedback_delay_ticks=delay,
        tcp_reference_error_mm_p95=float(np.percentile(errors,95)),below_reference_mm_max=float(max(0,np.max(sag))),
        tcp_requested_error_mm_p95=float(np.percentile([x['requested_error_mm'] for x in history],95)),
        maximum_velocity_rad_s=max_velocity,maximum_motor_torque_nm=max_force,protection_rows=emergency)


windows=[]
for event in (235.376334961,283.896298365,296.776381883):
    prior=np.flatnonzero((t>=event-4.)&(t<=event-.6)&~following&(np.max(abs(velocity),axis=1)<.03)&(np.max(abs(refv),axis=1)<1e-8))
    if not len(prior):raise ValueError(f'No stationary initialization before{event}')
    lo=int(prior[-1]);hi=int(np.searchsorted(t,event+.8));windows.append((lo,hi))
results=[]
if args.modes and args.output.is_file():results=json.loads(args.output.read_text())['results']
for lo,hi in windows:
    for inertia,stiction,delay in ((1.,1.,0),(.7,1.4,1),(1.3,1.4,1)):
        for mode in (args.modes or ['recorded_v1','tracking_v2']):
            result=run(lo,hi,mode,inertia,stiction,delay);results.append(result);print(json.dumps(result),flush=True)
report=dict(source=str(args.episode),results=results,hardware_validated=False,
    assumptions=['Own simulated feedback for each controller after initialization.',
                 'Constant initial external load chosen identically to make source initial support compatible with static friction.',
                 'Nominal coupled URDF inertia scaled0.7/1/1.3; assumed friction and0/1 tick feedback delay.'],
    limitations=['This conditional plant is not identified well enough to predict real millimeter sag or real vibration.',
                 'Recorded robot-joint target stream is fixed, not a re-simulation of the Pico operator.',
                 'No source observations are altered or interpolated.'])
args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
