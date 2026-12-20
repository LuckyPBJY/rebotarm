#!/usr/bin/env python3
"""Fixed-feedback full MIT-law replay; does not predict new physical motion."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
import h5py

ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--episode',required=True,type=Path)
ap.add_argument('--telemetry',required=True,type=Path);ap.add_argument('--deps-dir',required=True,type=Path)
ap.add_argument('--output',required=True,type=Path);ap.add_argument('--tracking-v2',action='store_true');args=ap.parse_args()
sys.path.insert(0,str(args.deps_dir.resolve()));PACKAGE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.joint_controller import Command
from rebot_b601_teleop.continuous_load_support import ContinuousLoadJointController,GravityFrame
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper
from rebot_b601_teleop.task_space_reference_shaper import TaskSpaceReferenceShaper
from rebot_b601_teleop.modal_velocity_feedback import ModalVelocityFeedback

with h5py.File(args.episode) as f:
    s=f['streams/state'];meta=json.loads(f.attrs['controller_live']);ns=s['t_mono_ns'][:];seq=s['feedback_sequence'][:]
    t=(ns-int(f.attrs['start_mono_ns']))/1e9;q=s['obs/qpos'][:,:6];qv=s['obs/qvel'][:,:6];target=s['action/qpos'][:,:6]
    recorded=s['cmd/qpos'][:,:6];rv=s['cmd/vel_ff'][:];rf=s['cmd/tau_ff'][:]
with args.telemetry.open() as f:rows=list(csv.DictReader(line for line in f if not line.startswith('#')))
stamps=np.array([int(r['t_mono_ns']) for r in rows]);first=int(np.searchsorted(stamps,ns[0]));allq=np.array([[float(r[f'qm{i}']) for i in range(1,7)] for r in rows]);choices=[]
for offset in range(-4,5):
    ix=(seq-seq[0]+first+offset).astype(int)
    if ix[0]>=0 and ix[-1]<len(rows):choices.append((float(np.max(abs(allq[ix]-q))),ix))
error,ix=min(choices,key=lambda v:v[0]);assert error<1e-4
dt=np.array([float(rows[i]['dt']) for i in ix]);following=np.array([bool(int(rows[i]['following'])) for i in ix])
exact='target_exact1' in rows[0]
if exact:
    dt=np.array([float(rows[i]['reference_dt_exact']) for i in ix])
    target=np.array([[float(rows[i][f'target_exact{j}']) for j in range(1,7)] for i in ix])
    recorded=np.array([[float(rows[i][f'reference_p_exact{j}']) for j in range(1,7)] for i in ix])
initial_bias=np.array([float(rows[ix[0]][f'hold_bias{i}']) for i in range(1,7)])
initial_holding=not following[0] and any(bool(int(r['following'])) for r in rows[:ix[0]])
model=GravityFF(meta['continuous_load_support']['model']['path'],allow_unvalidated=True)
results={};arrays={'t':t,'q':q,'following':following}
for candidate in (False,True):
    name=('tracking_v2' if candidate else 'recorded_v1') if args.tracking_v2 else ('progress_candidate' if candidate else 'continuous_baseline')
    feedback=ModalVelocityFeedback(model.model) if candidate and args.tracking_v2 else None
    metric=('reference_gated_joint_load' if candidate else meta['continuous_load_support']['residual_metric']) if args.tracking_v2 else ('joint_load' if candidate else 'global_pose')
    c=ContinuousLoadJointController(model,kp=meta['kp'],kd=meta['kd'],ki=meta['ki'],vmax=meta['shaper_vmax'][0],
        amax=meta['shaper_amax'],jmax=meta['shaper_jmax'],omega=meta['shaper_omega'],
        enable_hold_transfer=True,continuous_limit_guard=True,joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER,
        friction_comp=meta['friction_comp'],friction_fc=meta['friction_fc'],friction_ke=meta['friction_ke'],
        friction_kv=meta['friction_kv'],friction_rate=meta['friction_rate'],
        dynamic_friction_rate=meta['dynamic_friction_rate_nm_s'],smooth_velocity_limit=True,
        residual_metric=metric,velocity_feedback=feedback)
    kw=dict(omega=meta['shaper_omega'],lower=C.ARM_LOWER,upper=C.ARM_UPPER,
            synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2)
    task_reference=candidate or (args.tracking_v2 and meta.get('progress_candidate',{}).get('enabled',False))
    if task_reference:c.shaper=TaskSpaceReferenceShaper(meta['shaper_vmax'],meta['shaper_amax'],meta['shaper_jmax'],model=model.model,frame_name='gripper_tcp',direction_guard=True,**kw)
    else:c.shaper=SynchronizedReferenceShaper(meta['shaper_vmax'],meta['shaper_amax'],meta['shaper_jmax'],**kw)
    c.reset(recorded[0]);raw=c.gravity_support.validate_pose(q[0]);c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6))
    c.seed_residual(q[0],initial_bias);c._fric_static=rf[0]-raw-initial_bias
    c._last_command=Command(recorded[0].copy(),rv[0].copy(),c.kp.copy(),c.kd.copy(),rf[0].copy());c._holding=initial_holding
    positions=[recorded[0]];velocities=[rv[0]];torques=[rf[0]];biases=[initial_bias];guards=[];saturations=[];weights=[c._residual_joint_weights.copy()];extra=[np.zeros(6)]
    for i in range(1,len(t)):
        if following[i-1] and not following[i]:c.enter_hold(q[i])
        elif following[i] and not following[i-1]:c.resume_tracking(q[i])
        cmd=c.step(target[i],q[i],float(dt[i]),qv[i])
        positions.append(cmd.pos.copy());velocities.append(cmd.vel.copy());torques.append(cmd.tau.copy());biases.append(c.hold_bias.copy());weights.append(c._residual_joint_weights.copy())
        guards.append(c.limit_guard_emergency);saturations.append(c.hold_bias_saturated)
        extra.append(np.zeros(6) if feedback is None else feedback.applied.copy())
    p,v,ff,bias=map(np.array,(positions,velocities,torques,biases))
    drive=c.kp*(p-q)+np.minimum(c.kd,5.)*(v-qv)+ff
    report=dict(guard_emergency_rows=int(sum(guards)),support_saturation_rows=int(sum(saturations)),
        nonfinite_outputs=int(np.sum(~np.isfinite(np.c_[p,v,ff]))),
        maximum_velocity_rad_s=float(np.max(abs(v))),
        position_bound_violations=int(np.any((p<C.ARM_LOWER-1e-9)|(p>C.ARM_UPPER+1e-9),axis=1).sum()),
        maximum_ff_abs_nm=np.max(abs(ff),axis=0).tolist(),maximum_estimated_mit_torque_abs_nm=np.max(abs(drive),axis=0).tolist(),
        command_payload_exceeded_rows=int(np.any(abs(ff)>c.command_tau_limit+1e-7,axis=1).sum()),
        recorded_position_disagreement_deg_max=float(np.max(abs(np.degrees(p-recorded)))),selected_windows=[])
    report['recorded_ff_disagreement_nm_max']=float(np.max(abs(ff-rf)))
    report['maximum_added_velocity_feedback_nm']=np.max(abs(np.array(extra)),axis=0).tolist()
    report['velocity_error_sector_min_work']=float(np.min(np.sum((v-qv)*np.array(extra),axis=1)))
    for sec in ((235.376334961,283.896298365,296.776381883) if args.tracking_v2 else (5.196980945,49.216981351)):
        i=np.argmin(abs(t-sec));k=np.searchsorted(t,t[i]+.48)
        report['selected_windows'].append(dict(t_s=float(t[i]),residual_j2_j3_start_nm=bias[i,1:3].tolist(),residual_j2_j3_end_nm=bias[k,1:3].tolist(),added_velocity_feedback_nm=extra[i].tolist()))
    results[name]=report;arrays[name+'_p']=p;arrays[name+'_ff']=ff;arrays[name+'_bias']=bias;arrays[name+'_weights']=np.array(weights);arrays[name+'_extra']=np.array(extra);arrays[name+'_v']=v
    print(name,json.dumps(report),flush=True)
report=dict(comparisons=results,hardware_validated=False,source=str(args.episode),
    exact_target_and_period_used=exact,
    limitations=['Measured feedback remains the old run, so different force cannot predict new sag or stopping distance.',
                 ('Exact target/reference/period telemetry used; assess the explicit baseline reproduction error in this report.' if exact else
                  'Legacy CSV and saved float32 targets do not retain every internal trajectory state: reproduction is approximate.'),
                 'Support-budget pressure replay is necessary but not a physical acceptance test.'])
args.output.mkdir(parents=True,exist_ok=True);(args.output/'full_controller_replay.json').write_text(json.dumps(report,indent=2)+'\n')
np.savez_compressed(args.output/'full_controller_arrays.npz',**arrays)
