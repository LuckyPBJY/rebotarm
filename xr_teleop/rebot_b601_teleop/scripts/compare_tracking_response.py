#!/usr/bin/env python3
"""Replay recorded exact targets/periods through reference candidates, offline.

Actual feedback remains immutable. Reference improvement is not a prediction
of improved motor tracking. No robot, camera, or XR interfaces are imported.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pinocchio as pin

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE))


def load_trace(path):
    with path.open() as f:
        reader = csv.DictReader(line for line in f if not line.startswith('#'))
        names = ['t_mono_ns', 'reference_dt_exact', 'following', 'frozen', 'xr_grip']
        names += [prefix+str(i) for prefix in (
            'target_exact', 'reference_p_exact', 'reference_v_exact',
            'reference_a_exact', 'feedback_raw_position', 'feedback_raw_velocity', 'tauff') for i in range(1, 7)]
        rows = np.asarray([[float(row[k]) for k in names] for row in reader])
    d = {k:rows[:,i] for i,k in enumerate(names)}
    vector = lambda p:np.column_stack([d[p+str(i)] for i in range(1, 7)])
    return dict(ns=d['t_mono_ns'].astype(np.int64), dt=d['reference_dt_exact'],
        following=d['following'].astype(bool), frozen=d['frozen'].astype(bool),
        grip=d['xr_grip']>.9, target=vector('target_exact'), measured=vector('feedback_raw_position'),
        measured_v=vector('feedback_raw_velocity'), recorded_p=vector('reference_p_exact'),
        recorded_v=vector('reference_v_exact'), recorded_a=vector('reference_a_exact'),
        recorded_ff=vector('tauff'))


def definitions():
    return {
        'baseline': dict(tau=.04, tau_max=.2, a_scale=1.),
        'filter_40ms': dict(tau=.04, tau_max=None, a_scale=1.),
        'filter_20ms': dict(tau=.02, tau_max=None, a_scale=1.),
        'filter_20_80ms': dict(tau=.02, tau_max=.08, a_scale=1.),
        'unfiltered': dict(tau=0., tau_max=None, a_scale=1.),
        'accel_2': dict(tau=.04, tau_max=.2, a_scale=4/3),
        'accel_25': dict(tau=.04, tau_max=.2, a_scale=5/3),
        'filter_20_80ms_accel_2': dict(tau=.02, tau_max=.08, a_scale=4/3),
        'filter_20_200ms': dict(tau=.02, tau_max=.2, a_scale=1.),
        'filter_20_200ms_accel_2': dict(tau=.02, tau_max=.2, a_scale=4/3),
        'filter_10_200ms_accel_2': dict(tau=.01, tau_max=.2, a_scale=4/3),
    }


def simulate(trace, settings, model):
    from rebot_b601_teleop import config as C
    from rebot_b601_teleop.task_space_reference_shaper import TaskSpaceReferenceShaper
    amax=np.array([1.5]*3+[1.25]*3)
    amax[:3]*=settings['a_scale']
    shaper=TaskSpaceReferenceShaper([.7]*3+[.6]*3, amax, [100.]*3+[50.]*3,
        omega=7.5, lower=C.ARM_LOWER, upper=C.ARM_UPPER, synchronization='time',
        target_filter_tau=settings['tau'], target_filter_tau_max=settings['tau_max'],
        model=model, frame_name='gripper_tcp', direction_guard=True)
    shaper.reset(trace['recorded_p'][0], v=trace['recorded_v'][0], a=trace['recorded_a'][0])
    p=[shaper.p.copy()];v=[shaper.v.copy()];a=[shaper.a.copy()];cost=[];tau=[0.]
    reasons={};fallback_examples=[]
    for i in range(1,len(trace['ns'])):
        if trace['following'][i] != trace['following'][i-1]:
            shaper.reset(np.clip(trace['measured'][i],C.ARM_LOWER,C.ARM_UPPER))
        request=trace['target'][i] if trace['following'][i] else shaper.p.copy()
        began=time.perf_counter_ns()
        shaper.step(request,float(trace['dt'][i]))
        cost.append((time.perf_counter_ns()-began)/1e6)
        p.append(shaper.p.copy());v.append(shaper.v.copy());a.append(shaper.a.copy())
        tau.append(shaper.last_diagnostic.get('target_filter_tau_s',0.))
        if shaper.last_diagnostic.get('fallback'):
            reason=shaper.last_diagnostic['reason']
            reasons[reason]=reasons.get(reason,0)+1
            if len(fallback_examples)<3:
                fallback_examples.append(dict(row=i,following=bool(trace['following'][i]),
                    reference=shaper.p.tolist(),effective_target=shaper.effective_target.tolist(),reason=reason))
    p,v,a=map(np.asarray,(p,v,a))
    moving=trace['following'] & ~trace['frozen'] & (np.max(abs(trace['recorded_v']),axis=1)>.05)
    err=abs(p-trace['target'])
    changes=trace['following'][1:]==trace['following'][:-1]
    jerk=np.diff(a,axis=0)/trace['dt'][1:,None]
    checks=dict(finite=bool(np.isfinite(np.c_[p,v,a]).all()),
        position_bounds=bool(np.all((p>=C.ARM_LOWER-1e-9)&(p<=C.ARM_UPPER+1e-9))),
        speed=bool(np.all(abs(v)<=shaper.vmax+1e-8)),
        acceleration=bool(np.all(abs(a)<=amax+1e-8)),
        jerk=bool(np.all(abs(jerk[changes])<=shaper.jmax+1e-5)))
    result=dict(settings=settings,rows=len(p),checks=checks,
        action_reference_error_deg_p50=np.percentile(np.degrees(err[moving]),50,axis=0).tolist(),
        action_reference_error_deg_p95=np.percentile(np.degrees(err[moving]),95,axis=0).tolist(),
        action_reference_error_deg_max=np.max(np.degrees(err[moving]),axis=0).tolist(),
        action_reference_squared_error=float(np.mean(err[moving]**2)),
        recorded_reference_disagreement_deg_max=float(np.max(abs(np.degrees(p-trace['recorded_p'])))),
        recorded_reference_velocity_disagreement_rad_s_max=float(np.max(abs(v-trace['recorded_v']))),
        max_v=np.max(abs(v),axis=0).tolist(),max_a=np.max(abs(a),axis=0).tolist(),
        rms_acceleration=np.sqrt(np.mean(a[moving]**2,axis=0)).tolist(),
        rms_jerk=np.sqrt(np.mean(jerk[changes]**2,axis=0)).tolist(),
        fallback_count=shaper.fallback_count,fallback_reasons=reasons,fallback_examples=fallback_examples,
        task_accepted=shaper.task_accepted,
        computation_ms_p50_p95_max=np.percentile(cost,[50,95,100]).tolist())
    return result,dict(p=p,v=v,a=a,filter_tau=np.array(tau))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--telemetry',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--variants',nargs='+',choices=list(definitions()),default=['baseline'])
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    from rebot_b601_teleop import config as C
    trace=load_trace(args.telemetry)
    model=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)
    for name in args.variants:
        result,arrays=simulate(trace,definitions()[name],model)
        result.update(variant=name,offline_only=True,robot_accessed=False,
            telemetry=str(args.telemetry),telemetry_sha256=hashlib.sha256(args.telemetry.read_bytes()).hexdigest(),
            physical_motion_predicted=False)
        (args.output/(name+'.json')).write_text(json.dumps(result,indent=2)+'\n')
        np.savez_compressed(args.output/(name+'.npz'),**trace,**arrays)
        print(name,json.dumps(result),flush=True)


if __name__=='__main__':main()
