#!/usr/bin/env python3
"""Full control-law replay with immutable recorded feedback; no device access."""
import argparse,csv,json,sys
from pathlib import Path
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts')]
from compare_tracking_response import load_trace
from check_continuous_load_hardware import old_controller
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_test import replace_joint_controller
from rebot_b601_teleop.continuous_load_support import GravityFrame
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.motion_friction import load_motion_friction
from rebot_b601_teleop.joint_controller import Command
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--telemetry',type=Path,required=True);ap.add_argument('--review',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    trace=load_trace(args.telemetry);review=json.loads(args.review.read_text());ep=review['episodes'][0]
    start=ep['recording_log']['derived_B_start_ns'];end=ep['recording_log']['derived_B_end_ns']
    ix=np.flatnonzero((trace['ns']>=start-500_000_000)&(trace['ns']<=end))
    trace={k:v[ix] for k,v in trace.items()}
    assert not trace['following'][0] and np.max(abs(trace['recorded_v'][0]))<1e-10
    prefixes=['hold_bias','gapplied','velocity_feedback_tau','identified_friction_carried',
              'identified_friction_direction','identified_friction_origin']
    with args.telemetry.open() as f:
        rows=csv.DictReader(line for line in f if not line.startswith('#'))
        first=next(row for i,row in enumerate(rows) if i==ix[0])
    vector=lambda p:np.array([float(first[p+str(i)]) for i in range(1,7)])
    model_dir=PACKAGE/'profiles/accepted_20261110_dual_camera/models'
    results={}
    for candidate in [False,True]:
        name='tracking_response' if candidate else 'baseline'
        gravity=GravityFF(model_dir/'nominal_candidate.json',urdf_path=C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
        motion,_=load_motion_friction(model_dir/'friction_candidate_conservative.json',C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
        old=old_controller();amax=[2. if candidate else 1.5]*3+[1.25]*3
        old.shaper=SynchronizedReferenceShaper([.7]*3+[.6]*3,amax,[100.]*3+[50.]*3,
            omega=7.5,lower=C.ARM_LOWER,upper=C.ARM_UPPER,synchronization='time',
            target_filter_tau=.04,target_filter_tau_max=.2)
        c=replace_joint_controller(old,gravity,progress_candidate=True,motion_friction=motion,tracking_response=candidate)
        c.reset(trace['recorded_p'][0]);raw=c.gravity_support.validate_pose(trace['measured'][0])
        c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6))
        c.seed_residual(trace['measured'][0],vector('hold_bias')+vector('gapplied')-raw)
        c._fric_static=trace['recorded_ff'][0]-raw-c.hold_bias-vector('velocity_feedback_tau')
        c._holding=True
        motion.carried=vector('identified_friction_carried');motion.origin=vector('identified_friction_origin');motion.last_direction=vector('identified_friction_direction')
        c._last_command=Command(trace['recorded_p'][0].copy(),trace['recorded_v'][0].copy(),c.kp.copy(),c.kd.copy(),trace['recorded_ff'][0].copy())
        out={k:[] for k in ['p','v','ff','inertial','fault','guard','saturated','drive','a']}
        for i in range(len(ix)):
            if i:
                if trace['following'][i-1] and not trace['following'][i]:c.enter_hold(trace['measured'][i])
                elif trace['following'][i] and not trace['following'][i-1]:c.resume_tracking(trace['measured'][i])
                target=trace['target'][i] if trace['following'][i] else c.shaper.p.copy()
                cmd=c.step(target,trace['measured'][i],float(trace['dt'][i]),trace['measured_v'][i])
            else:cmd=c._last_command
            values=dict(p=cmd.pos,v=cmd.vel,ff=cmd.tau,a=c.shaper.a,
                inertial=np.zeros(6) if c.inertial_feedforward is None else c.inertial_feedforward.applied,
                fault=bool(c.load_support_fault),guard=c.limit_guard_emergency,saturated=c.hold_bias_saturated,
                drive=cmd.kp*(cmd.pos-trace['measured'][i])+np.clip(cmd.kd,0,5)*(cmd.vel-trace['measured_v'][i])+cmd.tau)
            for k,v in values.items():out[k].append(np.array(v).copy())
        out={k:np.asarray(v) for k,v in out.items()}
        report=dict(rows=len(ix),recorded_p_error_deg_max=float(np.max(abs(np.degrees(out['p']-trace['recorded_p'])))),
            recorded_ff_error_nm_max=float(np.max(abs(out['ff']-trace['recorded_ff']))),
            fault_rows=int(np.sum(out['fault'])),guard_rows=int(np.sum(out['guard'])),support_saturated_rows=int(np.sum(out['saturated'])),
            nonfinite=int(np.sum(~np.isfinite(np.c_[out['p'],out['v'],out['ff']]))),
            position_bound_rows=int(np.sum(np.any((out['p']<C.ARM_LOWER-1e-9)|(out['p']>C.ARM_UPPER+1e-9),axis=1))),
            payload_exceeded_rows=int(np.sum(np.any(abs(out['ff'])>c.command_tau_limit+1e-8,axis=1))),
            max_ff_nm=np.max(abs(out['ff']),axis=0).tolist(),max_inertial_nm=np.max(abs(out['inertial']),axis=0).tolist(),
            estimated_torque_exceeded_rows=int(np.sum(np.any(abs(out['drive'])>c.command_tau_limit+1e-8,axis=1))),
            max_estimated_torque_nm=np.max(abs(out['drive']),axis=0).tolist(),
            reference_fallbacks=c.shaper.fallback_count)
        results[name]=report
        np.savez_compressed(args.output/(name+'.npz'),ns=trace['ns'],measured=trace['measured'],target=trace['target'],**out)
        print(name,json.dumps(report),flush=True)
    result=dict(offline_only=True,robot_accessed=False,physical_motion_predicted=False,results=results,
        limitation='Fixed recorded feedback is a command-law/force-budget check; altered forces do not predict new robot motion. FF CSV is rounded; startup support reconstructed from the preceding stationary hold.')
    (args.output/'full_replay.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
