#!/usr/bin/env python3
"""Replay current and corrected IK inputs through the full V2 joint law.

The measured feedback is the original run. New outputs are command checks,
not predicted physical motion. Prefix CSV reconstructs the prior hold history.
"""
import argparse,csv,json,sys
from pathlib import Path
import h5py,numpy as np,pinocchio as pin


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('episode','telemetry','output','deps-dir'):
        ap.add_argument('--'+name,type=Path,required=True)
    ap.add_argument('--ik-arrays',type=Path)
    ap.add_argument('--friction-model',type=Path)
    ap.add_argument('--ik-key',default='pose_error_scaled_0.05_reg_0.001');a=ap.parse_args()
    sys.path[:0]=[str(a.deps_dir.resolve()),str(Path(__file__).resolve().parents[1])]
    from rebot_b601_teleop import config as C
    from rebot_b601_teleop.gravity_ff import GravityFF
    from rebot_b601_teleop.joint_controller import JointController
    from rebot_b601_teleop.continuous_load_test import replace_joint_controller
    from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
    with h5py.File(a.episode) as f:
        s=f['streams/state'];ns=s['t_mono_ns'][:];seq=s['feedback_sequence'][:]
        start=int(f.attrs['start_mono_ns']);meta=json.loads(f.attrs['controller_live'])
        measured=s['obs/qpos'][:,:6].astype(float);mv=s['obs/qvel'][:,:6].astype(float)
        saved_ff=s['cmd/tau_ff'][:].astype(float)
    with a.telemetry.open() as source:
        rows=[r for r in csv.DictReader(l for l in source if not l.startswith('#')) if int(r['t_mono_ns'])<=int(ns[-1])+20_000_000]
    stamps=np.array([int(r['t_mono_ns']) for r in rows]);first=np.searchsorted(stamps,ns[0])
    q=np.array([[float(r[f'qm{j}']) for j in range(1,7)] for r in rows]);choices=[]
    for off in range(-4,5):
        ix=(seq-seq[0]+first+off).astype(int)
        if ix[0]>=0 and ix[-1]<len(rows):choices.append((float(np.max(abs(q[ix]-measured))),ix))
    err,ix=min(choices,key=lambda item:item[0]);assert err<1e-4
    # This episode begins at a stationary explicit hold. Reconstruct that
    # recorded state rather than accumulating rounded, partially unavailable
    # pre-episode history through nonlinear trajectory-branch decisions.
    prefix_rows=int(ix[0]);had_prior_tracking=any(bool(int(r['following'])) for r in rows[:prefix_rows])
    rows=rows[ix[0]:ix[-1]+1];count=len(rows)
    assert len(rows)==len(ns),'Nonconsecutive episode snapshots'
    ix=np.arange(count);q=measured.copy()
    v=np.array([[float(r[f'qvel{j}']) for j in range(1,7)] for r in rows]);v[ix]=mv
    dt=np.array([float(r['reference_dt_exact']) for r in rows])
    target=np.array([[float(r[f'target_exact{j}']) for j in range(1,7)] for r in rows])
    recorded=np.array([[float(r[f'reference_p_exact{j}']) for j in range(1,7)] for r in rows])
    recorded_ff=np.array([[float(r[f'tauff{j}']) for j in range(1,7)] for r in rows])
    recorded_ff[ix]=saved_ff
    following=np.array([bool(int(r['following'])) for r in rows])
    assert not following[0] and np.max(np.abs([float(rows[0][f'vcmd{j}']) for j in range(1,7)]))==0., 'Stationary hold initialization is required'
    corrected=target.copy()
    if a.ik_arrays:
        ik=np.load(a.ik_arrays);assert len(ik['t'])==len(ix)
        corrected[ix]=np.where(following[ix,None],ik[a.ik_key],target[ix])
    elif not a.friction_model:ap.error('Supply --ik-arrays or --friction-model')
    model=GravityFF(meta['continuous_load_support']['model']['path'],allow_unvalidated=True)
    data=model.model.createData();frame=model.model.getFrameId('gripper_tcp')
    def fk(values):
        out=[]
        for pose in values:
            pin.framesForwardKinematics(model.model,data,np.r_[pose,0.,0.]);out.append(data.oMf[frame].translation.copy())
        return np.array(out)
    results={};arrays={'t':(ns-start)/1e9,'q':measured,'following':following[ix]}
    baseline_name='recorded_v3' if a.friction_model else 'recorded_v2'
    candidate_name='friction_v4' if a.friction_model else 'pose_error_v3'
    for name,goals in [(baseline_name,target),(candidate_name,corrected)]:
        old=JointController(6,kp=meta['kp'],kd=meta['kd'],ki=meta['ki'],vmax=meta['shaper_vmax'][0],
            omega=meta['shaper_omega'],amax=meta['shaper_amax'],jmax=meta['shaper_jmax'],
            enable_hold_transfer=True,continuous_limit_guard=True,joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
            friction_comp=meta['friction_comp'],friction_fc=meta['friction_fc'],friction_ke=meta['friction_ke'],
            friction_kv=meta['friction_kv'],friction_rate=meta['friction_rate'],
            dynamic_friction_rate=meta['dynamic_friction_rate_nm_s'],smooth_velocity_limit=True)
        old.shaper=SynchronizedReferenceShaper(meta['shaper_vmax'],meta['shaper_amax'],meta['shaper_jmax'],
            omega=meta['shaper_omega'],lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',
            target_filter_tau=.04,target_filter_tau_max=.2)
        c=replace_joint_controller(old,model,progress_candidate=True);c.reset(recorded[0])
        if a.friction_model and name==candidate_name:
            from rebot_b601_teleop.motion_friction import load_motion_friction
            c.motion_friction,_=load_motion_friction(a.friction_model,C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
            c.reset(recorded[0])
        from rebot_b601_teleop.continuous_load_support import GravityFrame
        from rebot_b601_teleop.joint_controller import Command
        raw=c.gravity_support.validate_pose(q[0]);c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6))
        initial_bias=np.array([float(rows[0][f'hold_bias{j}']) for j in range(1,7)])
        initial_extra=np.array([float(rows[0][f'velocity_feedback_tau{j}']) for j in range(1,7)])
        c.seed_residual(q[0],initial_bias);c._fric_static=recorded_ff[0]-raw-initial_bias-initial_extra
        c._holding=had_prior_tracking;c._last_command=Command(recorded[0].copy(),np.zeros(6),c.kp.copy(),c.kd.copy(),recorded_ff[0].copy())
        c.velocity_feedback.prepare(q[0],v[0],c.kp,c.kd,float(dt[0]))
        poses=[recorded[0].copy()];vel=[np.zeros(6)];ff=[recorded_ff[0].copy()];emergency=[False];saturated=[False];fault=[False]
        for i in range(1,count):
            if i and following[i-1] and not following[i]:c.enter_hold(q[i])
            elif i and following[i] and not following[i-1]:c.resume_tracking(q[i])
            cmd=c.step(goals[i],q[i],float(dt[i]),v[i])
            poses.append(cmd.pos.copy());vel.append(cmd.vel.copy());ff.append(cmd.tau.copy())
            emergency.append(c.limit_guard_emergency);saturated.append(c.hold_bias_saturated);fault.append(bool(c.load_support_fault))
        p,vc,tc=np.array(poses)[ix],np.array(vel)[ix],np.array(ff)[ix]
        # Mode transitions intentionally rebase position; assess continuity
        # only within an uninterrupted target stream.
        active=following[ix];interior=active[1:]&active[:-1]
        drive=c.kp*(p-measured)+np.minimum(c.kd,5.)*(vc-mv)+tc
        results[name]=dict(nonfinite=int(np.sum(~np.isfinite(np.c_[p,vc,tc]))),
            emergency_rows=int(np.array(emergency)[ix].sum()),saturation_rows=int(np.array(saturated)[ix].sum()),
            fault_rows=int(np.array(fault)[ix].sum()),
            position_bound_violations=int(np.any((p<C.ARM_LOWER-1e-7)|(p>C.ARM_UPPER+1e-7),axis=1).sum()),
            maximum_velocity_rad_s=float(np.max(abs(vc))),
            command_payload_exceeded_rows=int(np.any(abs(tc)>c.command_tau_limit+1e-7,axis=1).sum()),
            maximum_ff_nm=np.max(abs(tc),axis=0).tolist(),
            estimated_drive_abs_nm=np.max(abs(drive),axis=0).tolist(),
            estimated_motor_torque_exceeded_rows=int(np.any(abs(drive)>c.command_tau_limit+1e-7,axis=1).sum()),
            position_vs_recorded_deg_max=float(np.max(abs(np.degrees(p-recorded[ix])))),
            ff_vs_recorded_nm_max=float(np.max(abs(tc-recorded_ff[ix]))),
            interior_displacement_velocity_residual_rad_s_max=float(np.max(abs(np.diff(p,axis=0)/dt[ix[1:],None]-vc[1:])[interior])))
        arrays[name+'_p']=p;arrays[name+'_v']=vc;arrays[name+'_ff']=tc;arrays[name+'_tcp']=fk(p)
        print(name,json.dumps(results[name]),flush=True)
    a.output.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(a.output/'execution_arrays.npz',**arrays)
    (a.output/'execution_report.json').write_text(json.dumps(dict(source=str(a.episode),candidate=candidate_name,
        ik_key=a.ik_key,friction_model=str(a.friction_model) if a.friction_model else None,
        comparisons=results,excluded_prefix_rows=prefix_rows,hardware_started=False,
        baseline_force_reproduction_passed=results[baseline_name]['ff_vs_recorded_nm_max']<.01,
        usable_for_force_validation=results[baseline_name]['ff_vs_recorded_nm_max']<.01,
        limitations=['Recorded physical feedback is fixed. New torques do not predict measured new sag.',
                     'If baseline force history is not reproduced, force/guard comparisons are exploratory only, not an acceptance result.',
                     'Initialized from the recorded stationary hold; the initial velocity-filter history is not saved, so assess explicit force reproduction error.',
                     'Recorded IK thread schedule is unavailable; candidate uses stored control-cadence goals.']),indent=2)+'\n')


if __name__=='__main__':main()
