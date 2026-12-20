#!/usr/bin/env python3
"""Inspect delayed J2 starts in original recordings. No devices or state edits.

Near-zero-speed resistance is set-valued. These motor-report torque peaks are
conditional breakaway evidence, not an exact static-friction identification.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'))
from rebot_b601_teleop.gravity_ff import GravityFF


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis-dirs',type=Path,nargs='+',required=True)
    ap.add_argument('--gravity-model',type=Path,required=True);ap.add_argument('--friction-model',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    gravity=GravityFF(a.gravity_model,allow_unvalidated=True);friction=json.loads(a.friction_model.read_text());allrows=[];sessions=[]
    for p in a.analysis_dirs:
        b=dict(np.load(p/'analysis_arrays.npz'));tele=dict(np.load(p/'telemetry_arrays.npz'));d=dict(np.load(p/'derived_dynamics.npz'))
        t=b['t'];q=b['q'];v=tele['qvel2'];vr=b['v'][:,1];follow=b['following'];tau=b['torque'][:,1]
        G=d['G' if 'G' in d else 'gravity'][:,1];H=d['H' if 'H' in d else 'dynamic'][:,1];rows=[];last=-1.
        for i in range(6,len(t)-3):
            if not follow[i] or abs(v[i])<=.05 or abs(v[i-1])>.05 or t[i]-last<.25:continue
            sign=np.sign(v[i]);later=slice(i,i+3)
            if not np.all(v[later]*sign>.04):continue
            before=(t>=t[i]-.12)&(t<t[i])
            if np.sum(before)<4 or np.mean(abs(v[before]))>.03:continue
            eligible=(t>=t[i]-.18)&(t<=t[i]+.02)&follow&(vr*sign>.03)&(abs(v)<.06)&(abs(H)<.5)
            ids=np.flatnonzero(eligible)
            if not len(ids):continue
            corrected=np.array([gravity.torque(q[k])[1] for k in ids])
            fnom=sign*(tau[ids]-H[ids]-G[ids]);ffit=sign*(tau[ids]-H[ids]-corrected)
            k=int(np.argmax(ffit));index=int(ids[k]);load=abs(G[index])
            kinetic=friction['coulomb_nm'][1]+friction['load_coefficient'][1]*load
            if ffit[k]<=0:continue
            row=dict(onset_s=float(t[i]),peak_s=float(t[index]),direction=int(sign),
                nominal_load_nm=float(load),kinetic_model_nm=float(kinetic),
                observed_resistance_nominal_gravity_nm=float(fnom[k]),
                observed_resistance_fitted_gravity_nm=float(ffit[k]),ratio_to_kinetic=float(ffit[k]/kinetic),
                peak_measured_velocity_rad_s=float(v[index]),peak_reference_velocity_rad_s=float(vr[index]),
                dynamic_model_term_nm=float(H[index]))
            rows.append(row);last=t[i]
        sessions.append(dict(analysis_dir=str(p.resolve()),events=rows,
            ratio_to_kinetic_p10_p50_p90=np.percentile([r['ratio_to_kinetic'] for r in rows],[10,50,90]).tolist() if rows else None))
        allrows.extend(rows)
    report=dict(hardware_actions=False,observations_interpolated=False,sessions=sessions,
        total_events=len(allrows),limitations=[
            'Measured velocity must rise from a preceding0.12s low-speed interval and persist for3 samples; small/fast starts are not represented.',
            'Pre-onset peak torque is corrected by nominal inverse dynamics and one unvalidated gravity candidate.',
            'Motor torque bias, dynamic-model error, velocity quantization and unnoticed contact remain possible.',
            'No static-friction model or control policy is installed by this audit.'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    for s in sessions:
        print(Path(s['analysis_dir']).name,len(s['events']),s['ratio_to_kinetic_p10_p50_p90'])
    print('largest',sorted(allrows,key=lambda r:-r['ratio_to_kinetic'])[:5])


if __name__=='__main__':main()
