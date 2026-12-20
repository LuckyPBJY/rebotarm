#!/usr/bin/env python3
"""Validate a local plant against actual recorded MIT commands at each pose.

No controller is replayed or changed. Original native observations initialize
and assess the conditional plant. No observed state is interpolated/replaced.
"""
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np
import pinocchio as pin


def load_runs(folder):
    runs=[];active=None
    with (folder/'raw.csv').open() as stream:
        for row in csv.DictReader(stream):
            if None in row:continue
            if row['phase']=='sampling':
                if active is None:active={'rows':[],'terminal':None};runs.append(active)
                active['rows'].append(row)
            elif active is not None:
                active['terminal']=row
                if row['feedback_complete']=='1' and row['observation_current']=='1':active['rows'].append(row)
                active=None
    return runs


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--captures',type=Path,nargs='+',required=True)
    ap.add_argument('--calibration',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();cal=json.loads(args.calibration.read_text());best=cal['selected_on_slow_training_only']
    offset=float(cal['effective_local_load_offset_nm']);fc=float(cal['kinetic_friction_nm']);fs=float(best['static_force_nm']);width=float(best['velocity_weakening_width_rad_s'])
    results=[];arrays={};sources={str(args.calibration.resolve()):hashlib.sha256(args.calibration.read_bytes()).hexdigest()}
    # Declared before assessment: velocity fidelity is essential to this issue.
    tolerances=dict(position_error_deg_p95=.75,moving_velocity_rms_rad_s=.03,relative_peak_speed_error=.20)
    for folder in args.captures:
        manifest=json.loads((folder/'manifest.json').read_text());plan=json.loads(Path(manifest['source_plan']).read_text())
        urdf=Path(plan['urdf_path'])
        if hashlib.sha256(urdf.read_bytes()).hexdigest()!=plan['urdf_sha256']:raise ValueError('Recorded URDF changed')
        for path in (folder/'manifest.json',Path(manifest['source_plan']),urdf):
            sources[str(path.resolve())]=hashlib.sha256(path.read_bytes()).hexdigest()
        model=pin.buildModelFromUrdf(str(urdf));data=model.createData()
        for run_number,run in enumerate(load_runs(folder)):
            rows=run['rows'];joint=int(rows[0]['joint'])-1
            if joint!=2:continue
            def field(prefix,j=joint+1):return np.array([float(row[f'{prefix}{j}']) for row in rows])
            measured_q=field('feedback_raw_position');measured_v=field('feedback_raw_velocity')
            command_q,command_v,kp,kd,ff=[field(prefix) for prefix in ('reference','velocity_ff','kp','kd','torque_ff')]
            epochs=np.array([int(r['observation_read_end_ns']) for r in rows],dtype=np.int64);t=(epochs-epochs[0])/1e9
            if np.any(np.diff(t)<=0):raise ValueError('Native observation epochs must advance')
            q0=np.array([float(rows[0][f'feedback_raw_position{j}']) for j in range(1,7)])
            mass=float(pin.crba(model,data,np.r_[q0,0.,0.])[joint,joint])*best['inertia_scale']
            def gravity(q):return float(pin.computeGeneralizedGravity(model,data,np.r_[q,0.,0.])[joint])
            gcos=gravity(q0);plus=q0.copy();minus=q0.copy();plus[joint]+=.1;minus[joint]-=.1
            gsin=(gravity(plus)-gravity(minus))/(2*math.sin(.1))
            def advance(q,v,i):
                duration=float(t[i+1]-t[i]);steps=max(1,int(math.ceil(duration/.001)));h=duration/steps
                effective_kd=min(float(kd[i]),5.)
                for _ in range(steps):
                    angle=q-q0[joint];g=gcos*math.cos(angle)+gsin*math.sin(angle)+offset
                    motor=kp[i]*(command_q[i]-q)+effective_kd*(command_v[i]-v)+ff[i]
                    motor=min(27.,max(-27.,motor))
                    rhs=mass*v+h*(motor+effective_kd*v-g)
                    friction=fs if abs(v)<.004 else fc+(fs-fc)*math.exp(-(v/width)**2)
                    v=math.copysign(max(0.,abs(rhs)-h*friction)/(mass+h*effective_kd),rhs)
                    q+=h*v
                return q,v
            q=float(measured_q[0]);v=float(measured_v[0]);pred_q=[q];pred_v=[v];one_step_errors=[]
            for i in range(len(rows)-1):
                q,v=advance(q,v,i);pred_q.append(q);pred_v.append(v)
                _,one_v=advance(float(measured_q[i]),float(measured_v[i]),i)
                one_step_errors.append(one_v-measured_v[i+1])
            pred_q=np.array(pred_q);pred_v=np.array(pred_v);moving=(abs(measured_v)>.015)|(abs(pred_v)>.015)
            pos95=float(np.percentile(abs(np.degrees(pred_q-measured_q)),95));velocity_rms=float(np.sqrt(np.mean((pred_v[moving]-measured_v[moving])**2)))
            actual_peak=float(abs(measured_v).max());predicted_peak=float(abs(pred_v).max());peak_error=abs(predicted_peak/actual_peak-1.)
            terminal=run['terminal'];speed_stop=bool(terminal and terminal['reason']=='measured_speed');missed=speed_stop and predicted_peak<.2
            passed=pos95<=.75 and velocity_rms<=.03 and peak_error<=.20 and not missed
            result=dict(capture=str(folder.resolve()),run=run_number,profile=rows[0].get('experiment_profile','recorded_V4'),
                rows=len(rows),position_error_deg_p95=pos95,moving_velocity_rms_rad_s=velocity_rms,
                measured_peak_speed_rad_s=actual_peak,predicted_peak_speed_rad_s=predicted_peak,
                relative_peak_speed_error=peak_error,one_step_velocity_rms_rad_s=float(np.sqrt(np.mean(np.array(one_step_errors)**2))),
                actual_speed_guard_stop=speed_stop,model_missed_actual_speed_stop=missed,strict_reproduction_passed=passed,
                nominal_inertia_at_this_pose_kg_m2=mass,terminal_reason=terminal['reason'] if terminal else None)
            # Freeze every scalar input used by advance(), including raw epochs.
            # A live owner's CSV may keep growing with hold rows after this run.
            key=f'capture{len(results)+1}'
            frozen=dict(t=t,measured_q=measured_q,measured_v=measured_v,
                predicted_q=pred_q,predicted_v=pred_v,observation_read_end_ns=epochs,
                command_q=command_q,command_v=command_v,kp=kp,kd=kd,ff=ff,q0=q0,
                plant_parameters=np.array([mass,gcos,gsin,offset,fc,fs,width]))
            result['frozen_inputs_prefix']=key
            result['frozen_inputs_sha256']={name:hashlib.sha256(value.tobytes()).hexdigest()
                for name,value in frozen.items()}
            results.append(result);arrays.update({key+'_'+name:value for name,value in frozen.items()})
            print(json.dumps(result),flush=True)
    report=dict(hardware_commands_issued=False,observations_interpolated=False,recorded_commands_modified=False,
        controller_replay_used=False,declared_tolerances=tolerances,results=results,
        all_physical_reproduction_cases_passed=bool(results) and all(r['strict_reproduction_passed'] for r in results),
        damping_solution_validated_for_hardware=False,
        source_sha256={**sources,str(Path(__file__).resolve()):hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        limitations=['Five other axes are assumed locked; small observed coupled motion is not modeled.',
            'A recorded command is held from its observation epoch until the next observation; actual transport/actuation delays are not identified.',
            'Nominal inertia and a local load/friction fit are conditional assumptions; physical torque/current loops are not separately identified.',
            'Motor velocity and torque are quantized; original observations remain unchanged.',
            'A failed velocity reproduction gate invalidates using this model as proof of a new damping solution.'])
    args.output.mkdir(parents=True,exist_ok=True);(args.output/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(args.output/'validation_arrays.npz',**arrays)


if __name__=='__main__':main()
