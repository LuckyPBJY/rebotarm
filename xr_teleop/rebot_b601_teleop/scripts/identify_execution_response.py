#!/usr/bin/env python3
"""Offline execution/friction diagnostics with held-out episodes.

Feedback remains original. Local velocity slopes are derived quantities, not
replacement/interpolation of stored states. Effective friction/load fits are
not unique physical identification of a gearbox or motor fault.
"""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares

PACKAGE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(PACKAGE),str(PACKAGE.parents[1]/'tools')]
from rebot_b601_teleop import config as C
from audit_native_actuator_response import wire_value


def load(telemetry,session):
    with telemetry.open() as f:
        reader=csv.DictReader(line for line in f if not line.startswith('#'))
        names=[n for n in reader.fieldnames if n in ['t_mono_ns','feedback_read_end_ns','sdk_fault','feedback_fault','frozen','load_ready','load_fault','inertial_ff_fault'] or
            any(n.startswith(p) and n[len(p):].isdigit() for p in ['feedback_raw_position','feedback_raw_velocity','feedback_raw_torque','sdk_last_pos','sdk_last_vel','sdk_last_kp','sdk_last_kd','sdk_last_tau','reference_p_exact','reference_v_exact','reference_a_exact','identified_friction_dynamic','identified_friction_carried','identified_friction_guard_scale','gapplied','hold_bias','inertial_ff','velocity_feedback_tau','task_velocity_feedback_tau','equilibrium_motion_tau'])]
        matrix=np.asarray([[float(row[n]) for n in names] for row in reader])
    fields={n:matrix[:,i] for i,n in enumerate(names)}
    vector=lambda p:np.column_stack([fields[p+str(i)] for i in range(1,7)])
    task=(vector('task_velocity_feedback_tau') if 'task_velocity_feedback_tau1' in fields else np.zeros((len(matrix),6)))
    equilibrium=(vector('equilibrium_motion_tau') if 'equilibrium_motion_tau1' in fields else np.zeros((len(matrix),6)))
    epochs=fields['feedback_read_end_ns'].astype('int64');clock=fields['t_mono_ns'].astype('int64')
    t=(epochs-epochs[0])/1e9
    episode=np.full(len(t),-1,dtype=int);windows=[]
    diagnostics=session.parent/'_capture_diagnostics'/session.name
    for i,path in enumerate(sorted(session.glob('ep_*.h5'))):
        with (diagnostics/(path.stem+'.jsonl')).open() as f:start=json.loads(next(f))['processed_ns']
        end=json.loads((diagnostics/(path.stem+'.json')).read_text())['end_mono_ns']
        episode[(clock>=start)&(clock<=end)]=i
        windows.append(dict(name=path.name,start_ns=start,end_ns=end))
    q=vector('feedback_raw_position');v=vector('feedback_raw_velocity');tau=vector('feedback_raw_torque')
    acc=np.zeros_like(v)
    for i,stamp in enumerate(t):
        a=np.searchsorted(t,stamp-.06);b=np.searchsorted(t,stamp+.06)
        x=t[a:b]-t[a:b].mean()
        acc[i]=x@v[a:b]/(x@x) if x@x>0 else 0.
    model=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH);data=model.createData();fid=model.getFrameId(C.TCP_FRAME_NAME)
    gravity=[];dynamic=[];xyz=[];mass=[]
    for row,vel,a in zip(q,v,acc):
        q8=np.r_[row,0.,0.];v8=np.r_[vel,0.,0.];a8=np.r_[a,0.,0.]
        g=pin.computeGeneralizedGravity(model,data,q8)[:6].copy()
        h=pin.rnea(model,data,q8,v8,a8)[:6].copy()-g
        pin.framesForwardKinematics(model,data,q8)
        xyz.append(data.oMf[fid].translation.copy());gravity.append(g);dynamic.append(h)
        mass.append(pin.crba(model,data,q8)[:6,:6].copy())
    healthy=(fields['sdk_fault']==0)&(fields['feedback_fault']==0)&(fields['frozen']==0)&(fields['load_ready']==1)&(fields['load_fault']==0)&(fields['inertial_ff_fault']==0)
    return dict(t=t,epochs=epochs,clock=clock,episode=episode,windows=windows,q=q,v=v,tau=tau,acc=acc,
        gravity=np.array(gravity),dynamic=np.array(dynamic),xyz=np.array(xyz),mass=np.array(mass),healthy=healthy,
        reference_p=vector('reference_p_exact'),reference_v=vector('reference_v_exact'),reference_a=vector('reference_a_exact'),
        assist=vector('identified_friction_dynamic'),guard_scale=vector('identified_friction_guard_scale'),
        p=vector('sdk_last_pos'),vr=vector('sdk_last_vel'),kp=vector('sdk_last_kp'),kd=vector('sdk_last_kd'),ff=vector('sdk_last_tau'),
        carried=vector('identified_friction_carried'),task_velocity_feedback=task,equilibrium_motion=equilibrium,
        static=vector('sdk_last_tau')-vector('gapplied')-vector('hold_bias')-vector('inertial_ff')
            -vector('velocity_feedback_tau')-vector('identified_friction_dynamic')-task-equilibrium)


def fit_load(X,y):
    return least_squares(lambda w:X@w-y,[1.,0.,1.8,0.],
        bounds=([.65,-3.,0.,0.],[1.4,3.,6.,6.]),loss='soft_l1',f_scale=.2).x


def error_stats(x):
    return dict(samples=len(x),median_abs_Nm=float(np.median(abs(x))),
        p95_abs_Nm=float(np.percentile(abs(x),95)),rms_Nm=float(np.sqrt(np.mean(x*x)))) if len(x) else None


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for n in ['telemetry','session','output']:ap.add_argument('--'+n,type=Path,required=True)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=True);d=load(args.telemetry,args.session)
    training=d['healthy']&(d['episode']==0);report=dict(offline_only=True,robot_accessed=False,
        source_telemetry=str(args.telemetry.resolve()),source_sha256=hashlib.sha256(args.telemetry.read_bytes()).hexdigest(),
        training_episode='ep_0000.h5',held_out_episodes=['ep_0001.h5','ep_0002.h5'],joints={})
    for j in [1,2]:
        p=wire_value(d['p'][:,j],-12.5,12.5,16);vr=wire_value(d['vr'][:,j],-10,10,12)
        kp=wire_value(d['kp'][:,j],0,500,12);kd=wire_value(np.clip(d['kd'][:,j],0,5),0,5,12)
        ff=wire_value(d['ff'][:,j],-28,28,12);pairings=[]
        for shift in range(5):
            obs=np.arange(max(1,shift),len(p));src=obs-shift;use=training[obs]&training[src]
            prediction=kp[src]*(p[src]-d['q'][obs,j])+kd[src]*(vr[src]-d['v'][obs,j])+ff[src]
            pairings.append(dict(command_shift_frames=shift,causally_preceding=shift>0,
                metrics=error_stats(prediction[use]-d['tau'][obs[use],j])))
        # Select only preceding successful commands; same-row fields were
        # submitted after the feedback read and are not a causal torque input.
        selected=min(pairings[1:],key=lambda r:r['metrics']['rms_Nm'])['command_shift_frames']
        force_validation=[]
        for label,window in enumerate(d['windows']):
            obs=np.arange(selected,len(p));src=obs-selected;use=d['healthy'][obs]&(d['episode'][obs]==label)
            pred=kp[src]*(p[src]-d['q'][obs,j])+kd[src]*(vr[src]-d['v'][obs,j])+ff[src]
            force_validation.append(dict(episode=window['name'],held_out=label>0,
                preceding_command=error_stats(pred[use]-d['tau'][obs[use],j])))
        usable=d['healthy']&(d['episode']>=0)&(abs(d['v'][:,j])>.05)&(abs(d['v'][:,j])<.65)
        usable&=(abs(d['dynamic'][:,j])<.4)&(np.max(abs(d['acc']),axis=1)<4.)&(d['xyz'][:,2]>.12)
        X=np.c_[d['gravity'][:,j],np.ones(len(p)),np.sign(d['v'][:,j]),d['v'][:,j]]
        y=d['tau'][:,j]-d['dynamic'][:,j];w=fit_load(X[usable&training],y[usable&training])
        validations=[]
        for label,window in enumerate(d['windows']):
            mask=usable&(d['episode']==label)
            validations.append(dict(episode=window['name'],held_out=label>0,
                positive_samples=int(np.sum(mask&(d['v'][:,j]>0))),negative_samples=int(np.sum(mask&(d['v'][:,j]<0))),
                fitted_residual=error_stats((X@w-y)[mask]),nominal_residual=error_stats((d['gravity'][:,j]-y)[mask])))
        stall=d['healthy']&(d['episode']>=0)&(abs(d['reference_v'][:,j])>.05)&(np.sign(d['reference_v'][:,j])*d['v'][:,j]<.02)&(d['xyz'][:,2]>.12)
        cuts=np.diff(np.r_[False,stall,False].astype(int));events=[]
        for a,b in zip(np.flatnonzero(cuts==1),np.flatnonzero(cuts==-1)):
            if b-a<3 or d['t'][b-1]-d['t'][a]<.04:continue
            sign=np.sign(d['reference_v'][a,j])
            persistent=np.convolve((sign*d['v'][:,j]>.04).astype(int),np.ones(3,dtype=int),mode='valid')==3
            same=np.flatnonzero(persistent&(np.arange(len(p)-2)>=a)&(np.arange(len(p)-2)<b+30))
            onset=int(same[0]) if len(same) else None
            onset=onset if onset is not None and d['episode'][onset]==d['episode'][a] and np.all(sign*d['reference_v'][a:onset+1,j]>0) else None
            near=np.arange(max(0,a-3),min(len(p),b+2));near=near[(abs(d['v'][near,j])<.06)&(abs(d['dynamic'][near,j])<.5)]
            resistance=sign*(d['tau'][near,j]-w[0]*d['gravity'][near,j]-w[1]-d['dynamic'][near,j])
            label=int(d['episode'][a]);start=d['windows'][label]['start_ns']
            prior=np.arange(np.searchsorted(d['t'],d['t'][a]-.12),a)
            prior=prior[d['episode'][prior]==label]
            near_static=bool(len(prior)>=3 and np.mean(abs(d['v'][prior,j]))<.025
                and np.mean(abs(d['v'][a:b,j]))<.025)
            kind=('near_static_start' if near_static else
                  'opposite_direction_braking' if np.mean(sign*d['v'][a:b,j])<-.025 else 'slow_tracking')
            events.append(dict(episode=d['windows'][label]['name'],at_s=float((d['clock'][a]-start)/1e9),
                index=int(a),end_index=int(b),direction=int(sign),stall_s=float(d['t'][b-1]-d['t'][a]),
                kind=kind,onset_index=onset,near_static=near_static,
                onset_delay_s=None if onset is None else float(d['t'][onset]-d['t'][a]),
                guard_scale_min=float(d['guard_scale'][a:b,j].min()),assist_abs_max_Nm=float(abs(d['assist'][a:b,j]).max()),
                resistance_p90_Nm=float(np.percentile(resistance,90)) if len(resistance) else None,
                resistance_max_Nm=float(resistance.max()) if len(resistance) else None,
                nominal_load_Nm=float(np.median(d['gravity'][a:b,j])),q_at_start=d['q'][a].tolist()))
        report['joints'][f'J{j+1}']=dict(torque_pairing_grid=pairings,selected_preceding_command_shift=selected,
            torque_consistency=force_validation,kinetic_fit_parameters=w.tolist(),
            kinetic_parameter_order=['nominal_gravity_scale_nuisance','torque_offset_nuisance','coulomb','viscous'],
            kinetic_validation=validations,stalls=events,
            near_static_validation=[dict(episode=window['name'],held_out=label>0,
                events=[e for e in events if e['episode']==window['name'] and e['near_static']
                        and e['onset_delay_s'] is not None and e['onset_delay_s']<1.])
                for label,window in enumerate(d['windows'])])
    report['limitations']=['Motor torque scale and torque telemetry filtering are assumed; fitting host shifts does not identify physical delay.',
        'Local slopes of original velocity are nominal inverse-dynamics inputs, not rewritten recorded states.',
        'Free-space selection uses nominal TCP height>0.12m; unseen external contact is not definitively excluded.',
        'Gravity/offset are nuisance terms and are not installed as a new gravity model.',
        'Stall resistance peaks are conditional evidence, not uniquely identified mechanical static friction.']
    (args.output/'identification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    np.savez_compressed(args.output/'trace.npz',**{k:v for k,v in d.items() if isinstance(v,np.ndarray)})
    for name,r in report['joints'].items():
        print(name,'kinetic fit',r['kinetic_fit_parameters'],'validation',r['kinetic_validation'],flush=True)
        print(name,'stalls',len(r['stalls']),'preceding torque shift',r['selected_preceding_command_shift'],r['torque_consistency'],flush=True)


if __name__=='__main__':main()
