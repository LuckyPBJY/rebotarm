#!/usr/bin/env python3
"""Conditional long-hold counterexamples; no physical plant certification.

Use a fixed reference and synthetic weakening friction to test whether merely
retiring carried friction suffices. Keep original observations unchanged.
The out-of-interval negative control deliberately forces a false calibration
flag to expose why force-fit percentile bounds cannot authorize hardware use.
"""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pinocchio as pin

PACKAGE=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'
sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop.offline_support_projection import BoundedSupportProjection


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    args=ap.parse_args();root=args.directory
    review=json.loads((root/'hold_drift_force_balance_review.json').read_text())
    pairs=review['conditional_J2_even_odd_force_audit']['pairs']
    offsets=np.array([p['even_residual_nm'] for p in pairs])
    native=np.load(root/'j2_paired_load_inputs.npz',allow_pickle=False)
    from rebot_b601_teleop import config as C
    model=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH);data=model.createData()
    mass=float(pin.crba(model,data,np.r_[native['q'][0],0.,0.])[1,1])
    bias0=review['powered_hold']['holding_bias_start_end_nm'][0]
    nominal_offsets=np.percentile(offsets,[0,50,100])
    cases=[dict(true_load=float(load),inertia_scale=scale,kinetic_friction=floor,out_of_interval=False)
        for load,scale,floor in itertools.product(nominal_offsets,(.5,1.,2.),(.3,.6,.9))]
    cases.append(dict(true_load=1.2,inertia_scale=1.,kinetic_friction=.3,out_of_interval=True))
    # Three policies include a deliberately false qualification negative control.
    policies=('original','projection_with_forced_qualification','projection_with_interval_gate')
    expanded=[{**case,'policy':policy} for case in cases for policy in policies]
    q=np.zeros(len(expanded));v=np.zeros_like(q);bias=np.full_like(q,bias0);carry=bias.copy()
    true_load=np.array([r['true_load'] for r in expanded]);masses=mass*np.array([r['inertia_scale'] for r in expanded])
    fc=np.array([r['kinetic_friction'] for r in expanded]);kp=33.;kd=5.
    low=np.zeros(6);high=np.zeros(6);low[1]=min(offsets);high[1]=max(offsets)
    projections=[BoundedSupportProjection(low,high,axes=(1,)) for _ in expanded]
    qlog=[];vlog=[];blog=[];timeline=np.arange(0.,20.,.02)
    for t in timeline:
        for j,case in enumerate(expanded):
            if case['policy']=='original':continue
            b=np.zeros(6);b[1]=bias[j];c=np.zeros(6);c[1]=carry[j];mv=np.zeros(6);mv[1]=v[j]
            qualified=(not case['out_of_interval']) if case['policy']=='projection_with_interval_gate' else True
            result=projections[j].step(b,c,np.zeros(6),mv,.02,interval_qualified=qualified)
            bias[j],carry[j]=result.bias[1],result.carried[1]
        qlog.append(q.copy());vlog.append(v.copy());blog.append(bias.copy())
        # Continuous local spring/motor damping between 50Hz updates. Nominal
        # gravity cancels; true_load is the remaining conservative torque error.
        static=1.3*fc+(2.5-1.3*fc)*np.clip((8.-t)/5.,0.,1.)
        for _ in range(20):
            h=.001
            dry=np.where(abs(v)<.004,static,fc+(static-fc)*np.exp(-(v/.05)**2))
            rhs=masses*v+h*(-kp*q+bias-true_load)
            v=np.sign(rhs)*np.maximum(0.,abs(rhs)-h*dry)/(masses+h*kd)
            q+=h*v
    qlog=np.array(qlog);vlog=np.array(vlog);blog=np.array(blog)
    results=[]
    for j,case in enumerate(expanded):
        results.append({**case,'maximum_uncommanded_drift_deg':float(np.degrees(abs(qlog[:,j]).max())),
            'peak_velocity_rad_s':float(abs(vlog[:,j]).max()),'final_bias_nm':float(blog[-1,j]),
            'drift_below_0_1deg':bool(np.degrees(abs(qlog[:,j]).max())<.1)})
    in_scope=[r for r in results if not r['out_of_interval'] and r['policy']=='projection_with_interval_gate']
    output=dict(hardware_commands_issued=False,physical_parameters_changed=False,
        raw_observations_modified=False,physical_solution_validated=False,
        experiment='Conditional stationary reference with friction weakening; not a reproduction of the measured thermal or actuator dynamics.',
        load_interval_nm=[float(min(offsets)),float(max(offsets))],
        load_interval_physically_qualified=False,nominal_J2_inertia_kg_m2=mass,
        declared_drift_acceptance_deg=.1,
        within_interval_projection_cases=len(in_scope),
        within_interval_projection_drift_failures=sum(not r['drift_below_0_1deg'] for r in in_scope),
        results=results,
        conclusion='A smaller persistent force imbalance does not by itself guarantee zero drift when friction weakens. A wrong load interval can cause new drift; the interval gate must not be bypassed.',
        limitations=['Synthetic single-axis plant and friction weakening are counterexample fixtures, not identified physical dynamics.',
            'Pooled even-force extrema remain conditional on symmetric friction and nominal inertia.',
            'The fixture knows whether its true load lies in the interval; a physical runtime needs independent calibration and pose provenance.',
            'No claim of precise transient, thermal or whole-arm prediction is made.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__),PACKAGE/'rebot_b601_teleop/offline_support_projection.py',root/'hold_drift_force_balance_review.json',root/'j2_paired_load_inputs.npz',Path(C.DEFAULT_REAL_URDF_PATH))})
    out=root/'projection_uncertainty_stress';out.mkdir(exist_ok=True)
    (out/'review.json').write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(out/'arrays.npz',t=timeline,q=qlog,v=vlog,bias=blog)
    print(json.dumps(dict(within_interval_projection_cases=len(in_scope),within_interval_projection_drift_failures=output['within_interval_projection_drift_failures'])))
    for case in results[-3:]:print(json.dumps(case))


if __name__=='__main__':main()
