#!/usr/bin/env python3
"""Offline recorded-pose IK audit. Constructs kinematics only, never devices."""
import argparse,json,sys,time
from pathlib import Path
import h5py,numpy as np,placo,pinocchio as pin
import meshcat.transformations as tf
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.pose_error_ik import PoseErrorIK


def build(regularization, adaptive=False, scaled_manipulability=None, *, near_regularization=None,
          error_scale=.02, secondary_weight=None, urdf_path=None, frame_name='gripper_tcp'):
    robot=placo.RobotWrapper(str(urdf_path or C.DEFAULT_REAL_URDF_PATH))
    solver=placo.KinematicsSolver(robot);solver.mask_fbase(True);solver.enable_joint_limits(True);solver.dt=.02
    task=solver.add_frame_task(frame_name,np.eye(4));task.configure('right_arm','soft',1.)
    secondary=solver.add_manipulability_task(frame_name,'both',1.)
    secondary.configure('manipulability','soft',C.IK_MANIPULABILITY_WEIGHT)
    if regularization is not None:
        solver=PoseErrorIK(solver,robot,task,C.ARM_JOINT_NAMES,C.ARM_LOWER,C.ARM_UPPER,
                           [secondary],regularization,
                           near_regularization=(.1 if adaptive else regularization) if near_regularization is None else near_regularization,
                           error_scale=error_scale,frame_name=frame_name,
                           secondary_weight=(0. if scaled_manipulability is None else .03) if secondary_weight is None else secondary_weight,
                           secondary_error_scale=.05 if scaled_manipulability is None else scaled_manipulability)
    idx=np.array([robot.model.joints[robot.model.getJointId(n)].idx_q for n in C.ARM_JOINT_NAMES])
    return robot,solver,task,idx


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episode',required=True,type=Path);ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--regularization',nargs='+',type=float,default=[.001,.01,.1])
    ap.add_argument('--adaptive',action='store_true')
    ap.add_argument('--scaled-manipulability',nargs='+',type=float,default=[])
    ap.add_argument('--scaled-regularization',type=float,default=.001)
    a=ap.parse_args();a.output.mkdir(exist_ok=True,parents=True)
    with h5py.File(a.episode) as f:
        s=f['streams/state'];ns=s['t_mono_ns'][:];t=(ns-int(f.attrs['start_mono_ns']))/1e9
        q=s['obs/qpos'][:,:6].astype(float);goal=s['target/ee_pos'][:];quat=s['target/ee_quat'][:]
        active=s['flags/clutch_active'][:].astype(bool)&~s['flags/frozen'][:].astype(bool)
    presses=np.flatnonzero(active&~np.r_[False,active[:-1]])
    results={};arrays={'t':t,'q':q,'following':active,'goal':goal}
    modes=[(None,False,None),*((x,False,None) for x in a.regularization)]
    if a.adaptive:modes.append((.001,True,None))
    modes.extend((a.scaled_regularization,False,scale) for scale in a.scaled_manipulability)
    for reg,adaptive,scale in modes:
        name=(f'pose_error_scaled_{scale:g}_reg_{reg:g}' if scale is not None else
              ('pose_error_adaptive' if adaptive else ('legacy' if reg is None else f'pose_error_{reg:g}')))
        r,solver,task,idx=build(reg,adaptive,scale);stationary=[]
        for i in presses:
            r.state.q[idx]=q[i];r.state.qd[:]=0.;r.state.qdd[:]=0.;r.update_kinematics()
            task.T_world_frame=r.get_T_world_frame('gripper_tcp').copy()
            failures=0
            for _ in range(25):
                try:solver.solve(True)
                except RuntimeError:failures+=1
                r.update_kinematics()
            stationary.append(dict(t_s=float(t[i]),delta_deg=np.degrees(r.state.q[idx]-q[i]).tolist(),failures=failures))
        outputs=q.copy();poserr=[];roterr=[];steps=[];times=[];failures=0
        for i in range(len(t)):
            if not active[i]:continue
            seed=outputs[i-1] if i and active[i-1] else q[i]
            r.state.q[idx]=seed;r.state.qd[:]=0.;r.state.qdd[:]=0.;r.update_kinematics()
            target=tf.quaternion_matrix(quat[i]);target[:3,3]=goal[i];task.T_world_frame=target
            begin=time.perf_counter_ns()
            try:solver.solve(True)
            except RuntimeError:
                failures+=1;r.state.q[idx]=seed
            times.append((time.perf_counter_ns()-begin)/1e6);r.update_kinematics()
            outputs[i]=r.state.q[idx].copy();pose=r.get_T_world_frame('gripper_tcp')
            poserr.append(np.linalg.norm(pose[:3,3]-goal[i])*1000)
            roterr.append(np.linalg.norm(pin.log3(pose[:3,:3].T@target[:3,:3]))*180/np.pi)
            steps.append(np.max(abs(np.degrees(outputs[i]-seed))))
        results[name]=dict(stationary=stationary,stationary_max_joint_drift_deg=float(np.max(np.abs([x['delta_deg'] for x in stationary]))),
            position_error_mm_p50_p95_max=np.percentile(poserr,[50,95,100]).tolist(),
            rotation_error_deg_p50_p95_max=np.percentile(roterr,[50,95,100]).tolist(),
            step_deg_p50_p95_max=np.percentile(steps,[50,95,100]).tolist(),
            runtime_ms_p50_p95_p99_max=np.percentile(times,[50,95,99,100]).tolist(),failures=failures,
            nonfinite=int(np.sum(~np.isfinite(outputs))),
            bound_violations=int(np.any((outputs[active]<C.ARM_LOWER-1e-7)|(outputs[active]>C.ARM_UPPER+1e-7),axis=1).sum()),
            diagnostics=None if reg is None else solver.describe())
        arrays[name]=outputs
        print(name,json.dumps({k:v for k,v in results[name].items() if k!='stationary'}),flush=True)
    (a.output/'ik_audit.json').write_text(json.dumps(dict(source=str(a.episode),comparisons=results,hardware_started=False,
        limitations=['Recorded control cadence is not the unrecorded IK thread schedule; legacy trajectory reproduction is approximate.',
                     'Kinematics-only reference tests do not predict physical sag.']),indent=2)+'\n')
    np.savez_compressed(a.output/'ik_arrays.npz',**arrays)


if __name__=='__main__':main()
