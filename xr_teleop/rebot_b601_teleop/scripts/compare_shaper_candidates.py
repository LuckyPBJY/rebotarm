#!/usr/bin/env python3
"""Offline reference replay; output derivatives are computed from commands.

Replaying recorded IK targets is not a closed-loop dynamics simulation and cannot
predict actual torque, physical vibration or sag. Fast-stop resets are explicitly
excluded from continuous-motion jerk statistics.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config
from rebot_b601_teleop.reference_shaper import JointReferenceShaper
from rebot_b601_teleop.velocity_guard_shaper import VelocityGuardShaper


def replay(cls, targets, dts, segments, measured=None, intent=None):
    vmax,amax,jmax=config.shaper_limits(config.DEFAULT_SHAPER_VMAX)
    s=cls(vmax,amax,jmax,omega=config.SHAPER_OMEGA)
    vmax,amax,jmax=s.vmax,s.amax,s.jmax
    velocities=[];accelerations=[];jerks=[];lags=[]
    previous_segment=None;moving=False;previous_a=np.zeros(6)
    for i,(target,dt,segment) in enumerate(zip(targets,dts,segments)):
        if segment < 0:
            previous_segment=None
            continue
        if segment!=previous_segment:
            s.reset(np.zeros(6) if measured is None else measured[i])
            anchor=s.p.copy();previous_a=np.zeros(6);moving=intent is None
            previous_segment=segment
        moving=moving or (intent is not None and bool(intent[i]))
        target=target if moving else anchor
        dt=float(np.clip(dt,s.min_dt,s.max_dt))
        old_p,old_v,_=s.state
        p=s.step(target,dt)
        velocity=(p-old_p)/dt
        acceleration=(s.v-old_v)/dt
        jerk=(acceleration-previous_a)/dt
        velocities.append(velocity);accelerations.append(acceleration);jerks.append(jerk)
        lags.append(target-p);previous_a=acceleration
    if not velocities:
        return dict(continuous_rows=0)
    v,a,j,lag=map(np.asarray,[velocities,accelerations,jerks,lags])
    return dict(continuous_rows=len(v),peak_velocity_rad_s=abs(v).max(axis=0).tolist(),
                peak_acceleration_rad_s2=abs(a).max(axis=0).tolist(),
                peak_jerk_rad_s3=abs(j).max(axis=0).tolist(),
                jerk_limit_exceeded_joint_samples=int(np.sum(abs(j)>jmax+1e-6)),
                rms_joint_reference_lag_deg=np.rad2deg(np.sqrt(np.mean(lag**2,axis=0))).tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--telemetry',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    def softer(v, a, j, **kwargs):
        return VelocityGuardShaper([.75]*6,[5]*3+[3]*3,[100]*3+[50]*3,**kwargs)
    variants={'legacy':JointReferenceShaper,'velocity_guard':VelocityGuardShaper,'soft':softer}
    steps=250
    targets=np.full((steps,6),1.5)
    report=dict(limits=dict(vmax=.9,amax=[8,8,8,5,5,5],jmax=[200,200,200,100,100,100],omega=13),
                soft_limits=dict(vmax=.75,amax=[5,5,5,3,3,3],jmax=[100,100,100,50,50,50],omega=13),
                synthetic_step={name:replay(cls,targets,np.full(steps,.02),np.zeros(steps)) for name,cls in variants.items()},
                limitations=[__doc__.split('\n\n')[1]])
    if args.telemetry:
        # The controller may still be logging. Analyze only a complete-line prefix.
        raw=args.telemetry.read_bytes();raw=raw[:raw.rfind(b'\n')+1]
        data=np.genfromtxt(io.StringIO(raw.decode()),delimiter=',',names=True,skip_header=1)
        valid=(data['following']>0)&(data['returning']==0)&(data['frozen']==0)
        segments=np.full(len(data),-1);segment=-1
        for i in range(len(data)):
            if valid[i]:
                if i==0 or not valid[i-1]:segment+=1
                segments[i]=segment
        targets=np.column_stack([data[f'qik{j}'] for j in range(1,7)])
        measured=np.column_stack([data[f'qm{j}'] for j in range(1,7)])
        intent=data['tracking_motion_requested'] if 'tracking_motion_requested' in data.dtype.names else None
        report['telemetry']=dict(path=str(args.telemetry.resolve()),complete_prefix_bytes=len(raw),
                                 complete_prefix_sha256=hashlib.sha256(raw).hexdigest(),rows=len(data),
                                 variants={name:replay(cls,targets,data['dt'],segments,measured,intent) for name,cls in variants.items()})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    assert report['synthetic_step']['velocity_guard']['jerk_limit_exceeded_joint_samples']==0
    assert report['synthetic_step']['soft']['jerk_limit_exceeded_joint_samples']==0
    if 'telemetry' in report:
        assert report['telemetry']['variants']['velocity_guard']['jerk_limit_exceeded_joint_samples']==0
        assert report['telemetry']['variants']['soft']['jerk_limit_exceeded_joint_samples']==0


if __name__=='__main__':main()
