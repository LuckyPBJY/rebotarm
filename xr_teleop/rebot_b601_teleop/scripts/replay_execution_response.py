#!/usr/bin/env python3
"""Full controller fixed-feedback replay and historical baseline equivalence.

No devices are opened. Counterfactual command changes are not physical tracking
predictions. All recording/follow states are retained; normal release completes
the last goal, while explicit freezes use the existing supported stop.
"""
import argparse,csv,json,sys,tarfile,types
from pathlib import Path
import numpy as np
PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts')]
from compare_tracking_response import load_trace
from check_continuous_load_hardware import old_controller
import rebot_b601_teleop.continuous_load_test as adapter
from rebot_b601_teleop import config as C
from rebot_b601_teleop.continuous_load_support import GravityFrame
from rebot_b601_teleop.gravity_ff import GravityFF
from rebot_b601_teleop.motion_friction import load_motion_friction
from rebot_b601_teleop.joint_controller import Command
from rebot_b601_teleop.synchronized_reference_shaper import SynchronizedReferenceShaper


def archived_module(archive,name):
    filename=f'xr_teleop/rebot_b601_teleop/rebot_b601_teleop/{name}.py'
    with tarfile.open(archive) as f:source=f.extractfile(filename).read()
    module=types.ModuleType('rebot_b601_teleop._historical_'+name)
    module.__package__='rebot_b601_teleop';exec(compile(source,filename,'exec'),module.__dict__)
    return module


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--telemetry',type=Path,required=True);ap.add_argument('--review',type=Path,required=True)
    ap.add_argument('--candidate-model',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    trace=load_trace(args.telemetry);review=json.loads(args.review.read_text())
    start=review['episodes'][0]['recording_log']['derived_B_start_ns']-500_000_000
    end=review['episodes'][-1]['recording_log']['derived_B_end_ns']
    ix=np.flatnonzero((trace['ns']>=start)&(trace['ns']<=end));trace={k:v[ix] for k,v in trace.items()}
    assert np.max(abs(trace['recorded_v'][0]))<1e-10
    with args.telemetry.open() as f:
        rows=csv.DictReader(l for l in f if not l.startswith('#'))
        first=next(r for i,r in enumerate(rows) if i==ix[0])
    vector=lambda p:np.array([float(first[p+str(i)]) for i in range(1,7)])
    models=PACKAGE/'profiles/accepted_20261110_dual_camera/models'
    archive=PACKAGE/'profiles/test_20261110_tracking_response/runtime_snapshot.tar.gz'
    historic_friction=archived_module(archive,'motion_friction')
    historic_controller=archived_module(archive,'continuous_load_support').ContinuousLoadJointController
    current_controller=adapter.ContinuousLoadJointController;outputs={};results={}
    for mode in ['historical','baseline','candidate']:
        gravity=GravityFF(models/'nominal_candidate.json',urdf_path=C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
        if mode=='historical':motion=historic_friction.MotionFriction([0,2.39,1.74,0,0,0],coverage=.6)
        else:motion,_=load_motion_friction(args.candidate_model if mode=='candidate' else models/'friction_candidate_conservative.json',C.DEFAULT_REAL_URDF_PATH,allow_unvalidated=True)
        old=old_controller();old.shaper=SynchronizedReferenceShaper([.7]*3+[.6]*3,[2.]*3+[1.25]*3,
            [100.]*3+[50.]*3,omega=7.5,lower=C.ARM_LOWER,upper=C.ARM_UPPER,
            synchronization='time',target_filter_tau=.04,target_filter_tau_max=.2)
        adapter.ContinuousLoadJointController=historic_controller if mode=='historical' else current_controller
        try:c=adapter.replace_joint_controller(old,gravity,progress_candidate=True,motion_friction=motion,tracking_response=True)
        finally:adapter.ContinuousLoadJointController=current_controller
        c.reset(trace['recorded_p'][0]);raw=c.gravity_support.validate_pose(trace['measured'][0])
        c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6))
        c.seed_residual(trace['measured'][0],vector('hold_bias')+vector('gapplied')-raw)
        c._fric_static=trace['recorded_ff'][0]-raw-c.hold_bias-vector('velocity_feedback_tau')-vector('inertial_ff')-vector('identified_friction_dynamic')
        c._holding=not bool(trace['following'][0])
        motion.carried=vector('identified_friction_carried');motion.origin=vector('identified_friction_origin')
        motion.last_direction=vector('identified_friction_direction')
        c._last_command=Command(trace['recorded_p'][0].copy(),trace['recorded_v'][0].copy(),c.kp.copy(),c.kd.copy(),trace['recorded_ff'][0].copy())
        out={k:[] for k in ['p','v','ff','drive','guard','fault','a','assist','support']}
        for i in range(len(ix)):
            if i:
                # Logged following already includes release-finish activity;
                # it remains true after ordinary XR release. It also captures
                # startup and explicit freeze transitions in the real adapter.
                if not trace['following'][i] and trace['following'][i-1]:c.enter_hold(trace['measured'][i])
                elif trace['following'][i] and not trace['following'][i-1]:c.resume_tracking(trace['measured'][i])
                cmd=c.step(trace['target'][i],trace['measured'][i],float(trace['dt'][i]),trace['measured_v'][i])
            else:cmd=c._last_command
            values=dict(p=cmd.pos,v=cmd.vel,ff=cmd.tau,a=c.shaper.a,guard=c.limit_guard_emergency,
                fault=bool(c.load_support_fault),assist=motion.dynamic,support=c.hold_bias,
                drive=cmd.kp*(cmd.pos-trace['measured'][i])+np.clip(cmd.kd,0,5)*(cmd.vel-trace['measured_v'][i])+cmd.tau)
            for k,v in values.items():out[k].append(np.array(v).copy())
        out={k:np.array(v) for k,v in out.items()};outputs[mode]=out
        results[mode]=dict(rows=len(ix),recorded_reference_max_error_rad=float(abs(out['p']-trace['recorded_p']).max()),
            recorded_ff_max_error_nm=float(abs(out['ff']-trace['recorded_ff']).max()),
            guard_rows=int(out['guard'].sum()),fault_rows=int(out['fault'].sum()),nonfinite=int((~np.isfinite(np.c_[out['p'],out['v'],out['ff']])).sum()),
            max_ff_nm=abs(out['ff']).max(axis=0).tolist(),max_estimated_drive_nm=abs(out['drive']).max(axis=0).tolist(),
            drive_exceeded_rows=int(np.any(abs(out['drive'])>c.command_tau_limit+1e-8,axis=1).sum()),
            position_bound_rows=int(np.any((out['p']<C.ARM_LOWER-1e-9)|(out['p']>C.ARM_UPPER+1e-9),axis=1).sum()),
            reference_fallbacks=c.shaper.fallback_count)
        np.savez_compressed(args.output/(mode+'.npz'),ns=trace['ns'],**out)
        print(mode,json.dumps(results[mode]),flush=True)
    unchanged={k:bool(np.array_equal(outputs['historical'][k],outputs['baseline'][k])) for k in outputs['baseline']}
    same_reference=all(np.array_equal(outputs['baseline'][k],outputs['candidate'][k]) for k in ['p','v','a'])
    same_j2=all(np.array_equal(outputs['baseline'][k][:,1],outputs['candidate'][k][:,1]) for k in ['ff','support','assist'])
    report=dict(offline_only=True,robot_accessed=False,physical_motion_predicted=False,results=results,
        baseline_exact_against_sealed_source=unchanged,candidate_reference_exact=same_reference,candidate_j2_exact=same_j2)
    (args.output/'replay.json').write_text(json.dumps(report,indent=2)+'\n')
    assert all(unchanged.values()),unchanged
    assert same_reference and same_j2,(same_reference,same_j2)
    for r in results.values():
        assert r['recorded_reference_max_error_rad']<1e-8,r
        assert not any(r[k] for k in ['guard_rows','fault_rows','nonfinite','drive_exceeded_rows','position_bound_rows']),r


if __name__=='__main__':main()
