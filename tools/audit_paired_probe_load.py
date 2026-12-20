#!/usr/bin/env python3
"""Conditional same-pose/opposite-motion load audit, offline only.

Pair original samples, never averaged or interpolated robot observations.
Acceleration is a separate finite-difference diagnostic for nominal dynamics.
The even/odd force decomposition assumes approximately symmetric friction;
it cannot uniquely identify load independently of friction asymmetry.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pinocchio as pin


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--directory',type=Path,required=True)
    args=ap.parse_args();directory=args.directory
    report=json.loads((directory/'validation.json').read_text())
    recorded=np.load(directory/'validation_arrays.npz',allow_pickle=False)
    native=np.load(directory/'native_force_audit_inputs.npz',allow_pickle=False)
    results=[];packed={}
    for case in report['results']:
        key=case['frozen_inputs_prefix']
        manifest=json.loads((Path(case['capture'])/'manifest.json').read_text())
        plan=json.loads(Path(manifest['source_plan']).read_text())
        model=pin.buildModelFromUrdf(plan['urdf_path']);data=model.createData()
        q=native[key+'_feedback_raw_position'];v=native[key+'_feedback_raw_velocity'];tau=native[key+'_feedback_raw_torque'][:,2]
        t=recorded[key+'_t'];a=np.gradient(v,t,axis=0)
        nominal=np.empty(len(t));dynamic=np.empty(len(t))
        for i in range(len(t)):
            qi,vi,ai=np.r_[q[i],0.,0.],np.r_[v[i],0.,0.],np.r_[a[i],0.,0.]
            nominal[i]=pin.computeGeneralizedGravity(model,data,qi)[2]
            dynamic[i]=pin.rnea(model,data,qi,vi,ai)[2]-nominal[i]
        residual=tau-nominal-dynamic
        eligible=(abs(v[:,2])>.015)&(abs(dynamic)<.3)
        positive=np.flatnonzero(eligible&(v[:,2]>0));negative=np.flatnonzero(eligible&(v[:,2]<0))
        used=set();pairs=[]
        for i in positive:
            options=[j for j in negative if j not in used and
                abs(q[i,2]-q[j,2])<=np.radians(.15) and
                np.max(abs(q[i,[0,1,3,4,5]]-q[j,[0,1,3,4,5]]))<=np.radians(.15) and
                abs(abs(v[i,2])-abs(v[j,2]))<=.015]
            if not options:continue
            j=min(options,key=lambda j:abs(q[i,2]-q[j,2])+.05*abs(abs(v[i,2])-abs(v[j,2])))
            used.add(j)
            pairs.append(dict(positive_row=int(i),negative_row=int(j),
                even_residual_nm=float(.5*(residual[i]+residual[j])),
                odd_residual_nm=float(.5*(residual[i]-residual[j])),
                nominal_load_magnitude_nm=float(.5*(abs(nominal[i])+abs(nominal[j]))),
                q3_deg=float(np.degrees(q[i,2])),
                q_difference_deg=float(np.degrees(np.max(abs(q[i]-q[j])))),
                speed_magnitude_difference_rad_s=float(abs(abs(v[i,2])-abs(v[j,2])))))
        summary=dict(capture=key,profile=case['profile'],run=case['run'],pairs=len(pairs),
            eligible_positive=len(positive),eligible_negative=len(negative),
            even_residual_nm_p10_p50_p90=np.percentile([p['even_residual_nm'] for p in pairs],[10,50,90]).tolist() if pairs else None,
            odd_residual_nm_p10_p50_p90=np.percentile([p['odd_residual_nm'] for p in pairs],[10,50,90]).tolist() if pairs else None,
            pair_details=pairs)
        results.append(summary);packed.update({key+'_nominal_gravity':nominal,key+'_nominal_dynamic':dynamic,key+'_residual':residual})
        print(json.dumps({k:v for k,v in summary.items() if k!='pair_details'}))
    output=dict(hardware_commands_issued=False,observed_states_modified=False,
        model_dynamics_source='Nominal URDF, raw observed q/v, finite-difference diagnostic acceleration.',
        criteria=dict(max_pose_difference_deg=.15,max_speed_magnitude_difference_rad_s=.015,max_nominal_dynamic_torque_nm=.3),
        results=results,physical_calibration_validated=False,
        limitations=['Even force is load error plus any friction asymmetry, not independently identified gravity.',
            'Torque is motor-current-derived feedback; derivative noise and unknown drive dynamics remain.',
            'Samples at nearly equal poses are paired; no observed pose or time is interpolated or rewritten.',
            'A limited matched pair count does not establish full-workspace model validity.'],
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),directory/'validation.json',directory/'validation_arrays.npz',directory/'native_force_audit_inputs.npz')})
    (directory/'paired_load_audit.json').write_text(json.dumps(output,indent=2)+'\n')
    np.savez_compressed(directory/'paired_load_derived.npz',**packed)


if __name__=='__main__':main()
