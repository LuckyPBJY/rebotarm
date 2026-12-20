#!/usr/bin/env python3
"""Static resistance evidence from untouched motor observations; no device I/O.

Holding torque gives a lower bound on available static resistance under a
no-contact/model assumption. It does not uniquely identify breakaway capacity.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'xr_teleop/rebot_b601_teleop'))
from rebot_b601_teleop.gravity_ff import GravityFF


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--analysis-dirs',type=Path,nargs='+',required=True)
    ap.add_argument('--gravity-model',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();model=GravityFF(a.gravity_model,allow_unvalidated=True);rows=[]
    position_lsb=25/65535;velocity_half_lsb=np.array([10.]*3+[30.]*3)/4095
    for folder in a.analysis_dirs:
        b=dict(np.load(folder/'analysis_arrays.npz'));d=dict(np.load(folder/'derived_dynamics.npz'));tele=dict(np.load(folder/'telemetry_arrays.npz'))
        t=b['t'];q=b['q'];v=np.array([tele[f'qvel{j}'] for j in range(1,7)]).T
        G=d['G' if 'G' in d else 'gravity'];H=d['H' if 'H' in d else 'dynamic']
        fit=np.array([model.torque(value) for value in q]);nominal=b['torque']-G-H;fitted=b['torque']-fit-H
        selected=np.zeros(q.shape,bool)
        for i in range(len(t)):
            lo=int(np.searchsorted(t,t[i]-.1));hi=int(np.searchsorted(t,t[i]+.1))
            if hi-lo<8 or lo==0 or hi>=len(t) or np.max(np.diff(t[lo:hi]))>.03:continue
            # Two encoder bins across0.2s and near the velocity zero bin.
            selected[i]=(np.ptp(q[lo:hi],axis=0)<=2*position_lsb)&(np.max(abs(v[lo:hi]),axis=0)<=2*velocity_half_lsb)
            selected[i]&=abs(H[i])<.15
        joints=[]
        for j in range(6):
            ids=np.flatnonzero(selected[:,j]);largest=ids[np.argsort(abs(fitted[ids,j]))[::-1][:8]]
            joints.append(dict(joint=j+1,rows=len(ids),
                static_resistance_nominal_abs_nm_p50_p95_p99_max=np.percentile(abs(nominal[ids,j]),[50,95,99,100]).tolist() if len(ids) else None,
                static_resistance_fitted_abs_nm_p50_p95_p99_max=np.percentile(abs(fitted[ids,j]),[50,95,99,100]).tolist() if len(ids) else None,
                largest=[dict(t_s=float(t[i]),q_rad=float(q[i,j]),reported_velocity_rad_s=float(v[i,j]),
                    reported_torque_nm=float(b['torque'][i,j]),nominal_gravity_nm=float(G[i,j]),fitted_gravity_nm=float(fit[i,j]),
                    inverse_dynamics_term_nm=float(H[i,j]),fitted_resistance_nm=float(fitted[i,j])) for i in largest]))
        rows.append(dict(directory=str(folder.resolve()),joints=joints))
    report=dict(hardware_actions=False,observations_interpolated=False,original_data_modified=False,
        gravity_model_hardware_validated=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        position_quantization_rad=position_lsb,velocity_half_quantization_rad_s=velocity_half_lsb.tolist(),sessions=rows,
        limitations=['Stationary force residual is a lower bound on available static resistance, not an exact static-friction coefficient or a safe upper bound.',
            'Gravity/model bias, unnoticed contact and torque reporting/filtering remain possible explanations.',
            'Zero-bin velocities are signed half-LSB values; recorded nonzero velocity does not prove physical motion.',
            'Selection masks are used only for diagnosis; no original observations are replaced or deleted.',
            'No controller, runtime profile, URDF or simulation asset is changed by this audit.'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n')
    for session in rows:
        print(Path(session['directory']).name)
        for row in session['joints']:print('J',row['joint'],'rows',row['rows'],'abs fitted Nm',row['static_resistance_fitted_abs_nm_p50_p95_p99_max'])


if __name__=='__main__':main()
