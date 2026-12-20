#!/usr/bin/env python3
"""Conditional own-feedback experiments; no hardware, no simulation-asset edits.

Nominal rigid-body inertia with assumed breakaway/kinetic friction and delay.
Static thresholds are constrained to admit the observed initial hold, not fitted
from a completed physical experiment. Results can reject, never certify, a fix.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pinocchio as pin

PACKAGE=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'
sys.path[:0]=[str(PACKAGE),str(PACKAGE/'scripts'),'/tmp/rebotarm_shaper_eval_deps']
from prepare_joint_identification import build_recorded_controller
from rebot_b601_teleop.carried_friction_candidate import DissipativeCarriedFriction
from rebot_b601_teleop.continuous_load_support import GravityFrame
from rebot_b601_teleop.joint_controller import Command
from rebot_b601_teleop.joint_identification import ProbeSettings,make_legs,cruise
from rebot_b601_teleop.offline_dynamics import solve_implicit_friction


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--output',type=Path);args=ap.parse_args()
    manifest=json.loads((args.capture/'manifest.json').read_text());plan=json.loads(Path(manifest['source_plan']).read_text())
    with (args.capture/'raw.csv').open() as stream:
        initial=next(r for r in csv.DictReader(stream) if r['phase']=='sampling')
    def vec(name):return np.array([float(initial[f'{name}{j}']) for j in range(1,7)])
    center=vec('feedback_raw_position');bias=vec('hold_bias');carried=vec('friction_carried')
    plant=pin.buildModelFromUrdf(plan['urdf_path']);data=plant.createData();settings=ProbeSettings();leg=make_legs(center,settings)[0]
    g0=pin.computeGeneralizedGravity(plant,data,np.r_[center,0.,0.])[:6].copy()
    results=[]
    for inertia_scale,margin,delay in itertools.product((.7,1.3),(.02,.15,.4),(0,1)):
        kinetic=np.array([.15,.6,1.74,.25,.07,.05])
        # This constraint explains the conditional plant; no extra unknown load
        # is invented to force its dynamics to match the observed movement.
        static=np.maximum(abs(vec('torque_ff')-g0)+margin,1.1*kinetic)
        for candidate in (False,True):
            c=build_recorded_controller(plan['controller_live'],plan['controller_info'],plan['urdf_path'])
            if candidate:c.motion_friction=DissipativeCarriedFriction.from_baseline(c.motion_friction)
            c.reset(center);raw=c.gravity_support.validate_pose(center)
            c.gravity_support.frame=GravityFrame(raw,raw,1.,np.zeros(6));c.seed_residual(center,bias)
            c.motion_friction.origin=carried.copy();c.motion_friction.carried=carried.copy()
            c._holding=False;c._last_command=Command(*[vec(k) for k in ('reference','velocity_ff','kp','kd','torque_ff')])
            q=center.copy();v=np.zeros(6);past=[(q.copy(),v.copy())]
            max_drift3=0.;max_v=np.zeros(6);max_error2=0.;guards=0;max_bound=0.;first_j2=None
            max_motor_tau=np.zeros(6);max_kkt=0.;baseline_drift3=0.
            for tick in range(375):
                t=tick*.02;measured,mv=past[max(0,len(past)-1-delay)]
                target=center if t<3. else cruise(leg,t-3.,settings)[0]
                command=c.step(target,measured,.02,mv);guards+=int(c.limit_guard_emergency)
                if c.load_support_fault:raise RuntimeError(c.load_support_fault)
                kd=np.minimum(command.kd,5.)
                for _ in range(10):
                    h=.002;q8=np.r_[q,0.,0.];v8=np.r_[v,0.,0.]
                    mass=pin.crba(plant,data,q8)[:6,:6].copy()*inertia_scale
                    mass=.5*(mass+mass.T)
                    gravity=pin.computeGeneralizedGravity(plant,data,q8)[:6].copy()
                    nonlin=pin.nonLinearEffects(plant,data,q8,v8)[:6].copy()
                    coriolis=(nonlin-gravity)*inertia_scale
                    applied=np.clip(command.kp*(command.pos-q)+kd*(command.vel-v)+command.tau,-c.command_tau_limit,c.command_tau_limit)
                    max_motor_tau=np.maximum(max_motor_tau,abs(applied))
                    force=applied+kd*v
                    rhs=mass@v+h*(force-gravity-coriolis)
                    threshold=h*np.where(abs(v)<.004,static,kinetic)
                    step=solve_implicit_friction(mass+h*np.diag(kd),rhs,threshold,v)
                    v=step.velocity;q=q+h*v;max_kkt=max(max_kkt,step.impulse_residual)
                past.append((q.copy(),v.copy()))
                drift=abs(float(q[2]-center[2]));max_drift3=max(max_drift3,drift)
                if t<3.:baseline_drift3=max(baseline_drift3,drift)
                max_v=np.maximum(max_v,abs(v));max_error2=max(max_error2,abs(float(command.pos[1]-q[1])))
                from rebot_b601_teleop import config as C
                max_bound=max(max_bound,float(np.max(np.maximum(C.ARM_LOWER-q,q-C.ARM_UPPER))))
                if first_j2 is None and abs(q[1]-center[1])>np.radians(.05):first_j2=t+.02
                if not np.isfinite(np.r_[q,v]).all() or np.max(abs(v))>3.:raise RuntimeError('Conditional plant instability')
            result=dict(candidate=candidate,inertia_scale=inertia_scale,static_margin_nm=margin,feedback_delay_ticks=delay,
                J3_maximum_drift_deg=float(np.degrees(max_drift3)),J3_baseline_drift_deg=float(np.degrees(baseline_drift3)),
                J2_maximum_reference_error_deg=float(np.degrees(max_error2)),J2_motion_onset_s=first_j2,
                maximum_velocity_rad_s=max_v.tolist(),maximum_motor_torque_nm=max_motor_tau.tolist(),
                actual_bound_excess_deg=float(np.degrees(max(0.,max_bound))),guard_rows=guards,maximum_kkt_residual=max_kkt,
                assumed_static_friction_nm=static.tolist(),assumed_kinetic_friction_nm=kinetic.tolist())
            results.append(result);print(json.dumps(result),flush=True)
    comparisons=[]
    for i in range(0,len(results),2):
        old,new=results[i:i+2]
        comparisons.append(dict(inertia_scale=old['inertia_scale'],static_margin_nm=old['static_margin_nm'],feedback_delay_ticks=old['feedback_delay_ticks'],
            baseline_J3_drift_deg=old['J3_maximum_drift_deg'],candidate_J3_drift_deg=new['J3_maximum_drift_deg'],
            change_deg=new['J3_maximum_drift_deg']-old['J3_maximum_drift_deg']))
    report=dict(hardware_commands_issued=False,simulation_assets_modified=False,physical_prediction=False,hardware_validated=False,
        results=results,comparisons=comparisons,
        strict_J3_regression_cases=sum(r['change_deg']>1e-6 for r in comparisons),
        reproduced_measured_J3_excursion_cases=sum(r['baseline_J3_drift_deg']>=.9 for r in comparisons),
        candidate_promotable_to_hardware=False,
        rejection_reason='No physical improvement has been established; conditional plants do not reproduce the observed J3 excursion.',
        limitations=['The observed initial hold constrains an assumed static threshold; it does not identify real breakaway friction.',
            'Nominal URDF inertia, unquantized model feedback and assumed one-tick delays cannot prove real-arm stability.',
            'Unchanged input targets feed each controllers own conditional feedback; recorded feedback is never used to claim a new physical trajectory.',
            'A reduction in this single-joint model fixture does not establish the full teleoperation goal.'])
    output=args.output or args.capture/'diagnosis/friction_candidate_stress.json'
    output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
