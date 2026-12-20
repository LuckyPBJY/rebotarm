#!/usr/bin/env python3
"""Assess a certified-center handoff on the unchanged earlier stress cases.

The interval and static floor are fixture assumptions, NOT hardware-certified
values. The generic interval midpoint proof is checked on the same 27 synthetic
loads/inertias/friction cases and the previous wrong-calibration counterexample.
No raw observation is changed, resampled or sent to a physical device.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PACKAGE=Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'
sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop.offline_equilibrium_handoff import StaticEquilibriumHandoff,StationaryNativeEvidence


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--directory',type=Path,required=True)
    args=ap.parse_args();root=args.directory
    old=json.loads((root/'projection_uncertainty_stress/review.json').read_text())
    old_arrays=np.load(root/'projection_uncertainty_stress/arrays.npz',allow_pickle=False)
    cases=[r for r in old['results'] if r['policy']=='original']
    policies=('qualified_center','forced_wrong_calibration','insufficient_static_floor')
    expanded=[{**case,'policy':policy} for case in cases for policy in policies]
    timeline=old_arrays['t'];mass=old['nominal_J2_inertia_kg_m2']
    q=np.zeros(len(expanded));v=np.zeros_like(q)
    initial=json.loads((root/'hold_drift_force_balance_review.json').read_text())['powered_hold']['holding_bias_start_end_nm'][0]
    bias=np.full_like(q,initial);carried=bias.copy()
    true_load=np.array([r['true_load'] for r in expanded]);masses=mass*np.array([r['inertia_scale'] for r in expanded])
    fc=np.array([r['kinetic_friction'] for r in expanded])
    low=np.zeros(6);high=np.zeros(6);floor=np.zeros(6)
    low[1],high[1]=old['load_interval_nm'];floor[1]=1.3*.3
    good=StaticEquilibriumHandoff(low,high,floor,axes=(1,),actuation_uncertainty_nm=np.zeros(6));floor[1]=.3
    insufficient=StaticEquilibriumHandoff(low,high,floor,axes=(1,),actuation_uncertainty_nm=np.zeros(6))
    evidence=[StationaryNativeEvidence() for _ in expanded]
    qlog=[];vlog=[];blog=[]
    for t in timeline:
        for j,case in enumerate(expanded):
            b=np.zeros(6);b[1]=bias[j];c=np.zeros(6);c[1]=carried[j];mv=np.zeros(6);mv[1]=v[j]
            calibrated=(not case['out_of_interval']) or case['policy']=='forced_wrong_calibration'
            handoff=insufficient if case['policy']=='insufficient_static_floor' else good
            observed=np.zeros(6);observed[1]=q[j]
            stopped=evidence[j].observe(observed,np.zeros(6),mv,np.zeros(6),.02,fresh=True)
            result=handoff.step(b,c,np.zeros(6),mv,calibration_qualified=calibrated,additional_force_nm=np.array([0.,-33.*q[j]-5.*v[j],0.,0.,0.,0.]),stationary_evidence_qualified=stopped)
            bias[j],carried[j]=result.bias[1],result.carried[1]
        qlog.append(q.copy());vlog.append(v.copy());blog.append(bias.copy())
        # Same continuous model, friction schedule, native gains, integration
        # step and acceptance as the earlier pressure fixture.
        static=1.3*fc+(2.5-1.3*fc)*np.clip((8.-t)/5.,0.,1.)
        for _ in range(20):
            h=.001;dry=np.where(abs(v)<.004,static,fc+(static-fc)*np.exp(-(v/.05)**2))
            rhs=masses*v+h*(-33.*q+bias-true_load)
            v=np.sign(rhs)*np.maximum(0.,abs(rhs)-h*dry)/(masses+h*5.)
            q+=h*v
    qlog=np.array(qlog);vlog=np.array(vlog);blog=np.array(blog);results=[]
    for j,case in enumerate(expanded):
        results.append({**case,'maximum_uncommanded_drift_deg':float(np.degrees(abs(qlog[:,j]).max())),
            'peak_velocity_rad_s':float(abs(vlog[:,j]).max()),'final_bias_nm':float(blog[-1,j]),
            'drift_below_0_1deg':bool(np.degrees(abs(qlog[:,j]).max())<old['declared_drift_acceptance_deg'])})
    assessed=[r for r in results if r['policy']=='qualified_center' and not r['out_of_interval']]
    rejected=[r for r in results if r['policy']=='insufficient_static_floor']
    gate=all(r['final_bias_nm']==initial for r in rejected)
    output=dict(hardware_commands_issued=False,raw_observations_modified=False,
        physical_parameters_changed=False,physical_solution_validated=False,
        experiment='Same conditional holding fixture as the previous 3/27 failure result.',
        declared_acceptance_deg=old['declared_drift_acceptance_deg'],
        evaluated_cases=len(assessed),passed_cases=sum(r['drift_below_0_1deg'] for r in assessed),
        insufficient_margin_preserves_bias=gate,
        load_interval_nm=old['load_interval_nm'],assumed_static_friction_floor_nm=.39,
        force_uncertainty_radius_nm=float(good.force_radius[1]),
        remaining_static_margin_nm=float(.39-good.force_radius[1]-good.margin),
        load_interval_and_static_floor_physically_qualified=False,
        actuation_uncertainty_zero_is_fixture_assumption=True,
        interval_derived_from_same_recorded_pair_population_as_test_loads=True,
        results=results,
        limitations=['This is a conditional static/holding result, not independent physical validation.',
            'The 0.39Nm static-friction floor is a fixture assumption, not a certified hardware lower bound.',
            'An instantaneous force handoff is only allowed at fresh, fully stationary reference/feedback under the assumed certificate.',
            'Unknown load changes, dynamic following, contact and actual current-loop behavior remain unqualified.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in (
            Path(__file__),PACKAGE/'rebot_b601_teleop/offline_equilibrium_handoff.py',
            root/'projection_uncertainty_stress/review.json',root/'projection_uncertainty_stress/arrays.npz')})
    folder=root/'equilibrium_handoff_stress';folder.mkdir(exist_ok=True)
    (folder/'review.json').write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(folder/'arrays.npz',t=timeline,q=qlog,v=vlog,bias=blog)
    print(json.dumps({k:output[k] for k in ('evaluated_cases','passed_cases','insufficient_margin_preserves_bias','remaining_static_margin_nm','physical_solution_validated')}))


if __name__=='__main__':main()
