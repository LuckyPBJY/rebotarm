#!/usr/bin/env python3
"""Check supporting torque preservation and fast-stop braking at recorded releases.

This replays the reference/state handoff only. It does not predict real-arm
motion or establish the accuracy of the local load estimate.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.joint_controller import JointController,Command


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('telemetry',type=Path)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    d=np.genfromtxt(args.telemetry,delimiter=',',names=True,skip_header=1)
    t=d['t_mono_ns']/1e9
    events=[]
    for i in np.flatnonzero(np.diff(d['following'])==-1)+1:
        if np.any(d['returning'][i-1:i+1]) or d['frozen'][i]:continue
        end=i+1
        while end<len(d) and not d['following'][end] and not d['returning'][end] and t[end]-t[i]<2:end+=1
        if t[end-1]-t[i]<.3:continue
        jc=JointController(6,enable_hold_transfer=True)
        q=np.array([d[f'qm{j}'][i] for j in range(1,7)])
        p=np.array([d[f'qcmd{j}'][i-1] for j in range(1,7)])
        v=np.array([d[f'vcmd{j}'][i-1] for j in range(1,7)])
        ff=np.array([d[f'tauff{j}'][i-1] for j in range(1,7)])
        # Preserve the recorded torque residual as static support. Its exact
        # gravity/friction decomposition does not affect the continuity identity.
        dyn=jc.friction_kv*jc.friction_fc*np.tanh(v/jc.friction_eps_v)
        jc.reset(p);jc.shaper.reset(p,v=v)
        jc._fric_static=ff-dyn
        jc._last_command=Command(p,v,jc.kp.copy(),jc.kd.copy(),ff)
        before=jc.kp*(p-q)+jc.kd*v+ff
        jc.enter_hold(q)
        after=jc.kp*(jc.shaper.p-q)+jc.kd*jc.shaper.v+jc.hold_bias
        expected_brake_change=-jc.kd*v-dyn
        err=float(np.max(np.abs(after-before-expected_brake_change)))
        if np.any(jc.shaper.v) or np.any(jc.shaper.a):
            raise AssertionError('Fast stop retained desired motion')
        events.append(dict(index=int(i),max_support_transfer_error_nm=err,
                           saturated=jc.hold_bias_saturated,bias_nm=jc.hold_bias.tolist(),
                           intentional_brake_torque_change_nm=expected_brake_change.tolist()))
    if not events:raise ValueError('No usable clutch releases')
    result=dict(source=str(args.telemetry),events=events,
                assumptions='Recorded baseline kp=33; kd=[20,20,20,2,2,2]; no hardware motion predicted',
                max_support_error_nm=max(e['max_support_transfer_error_nm'] for e in events),
                pass_support_and_braking=all(e['max_support_transfer_error_nm']<1e-10 and not e['saturated'] for e in events))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(f"{len(events)} releases; max support transfer error {result['max_support_error_nm']:.3g} N m; passed={result['pass_support_and_braking']}")
    return 0 if result['pass_support_and_braking'] else 1


if __name__=='__main__':raise SystemExit(main())
