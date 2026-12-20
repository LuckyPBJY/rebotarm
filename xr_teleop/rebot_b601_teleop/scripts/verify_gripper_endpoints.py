#!/usr/bin/env python3
"""Operator-observed empty-gripper cycles; only motor J7 is registered/enabled."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.joint_controller import JointController


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cycles',type=int,default=3)
    ap.add_argument('--dry-run',action='store_true')
    args=ap.parse_args()
    if not 1<=args.cycles<=10:ap.error('cycles must be 1..10')
    lo,hi=C.GRIPPER_COMMAND_MIN_RAD,C.GRIPPER_COMMAND_MAX_RAD
    if not C.GRIPPER_OPEN_RAD<lo<hi:raise ValueError('Invalid calibrated endpoints')
    plan=[('initial_open',lo,1.)]
    for k in range(1,args.cycles+1):plan += [(f'close_{k}',hi,3.),(f'open_{k}',lo,3.)]
    print(f'Only J7: open command={lo:.9f}, closed={hi:.9f}, vmax={C.GRIPPER_VMAX}; cycles={args.cycles}',flush=True)
    if args.dry_run:
        print(json.dumps(plan));return 0
    import subprocess
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:argv=proc.read_bytes().split(b'\0')
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if any(Path(a.decode(errors='replace')).name=='teleop_real.py' for a in argv if a):
            raise RuntimeError('Stop teleop_real.py before this test')
    from motorbridge import Controller,Mode
    ctrl=Controller.from_dm_serial(C.DEFAULT_ARM_PORT,921600)
    motor=None;rows=[];reason=None;completed=[]
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S');prefix=Path(C.DEFAULT_LOG_DIR)/f'gripper_endpoint_cycles_{stamp}'
    prefix.parent.mkdir(exist_ok=True)
    try:
        motor=ctrl.add_damiao_motor(7,0x17,'4310')
        motor.request_feedback()
        st=None
        for _ in range(40):
            ctrl.poll_feedback_once();st=motor.get_state()
            if st is not None:break
            time.sleep(.005)
        if st is None:raise RuntimeError('No J7 feedback')
        initial=float(st.pos)
        if not C.GRIPPER_OPEN_RAD-.04<=initial<=hi+.04:
            raise RuntimeError(f'Start position {initial} outside calibrated range')
        gc=JointController(1,vmax=C.GRIPPER_VMAX,amax=C.GRIPPER_AMAX,jmax=C.GRIPPER_JMAX,
                           omega=C.GRIPPER_OMEGA,substeps=C.GRIPPER_SUBSTEPS,
                           kp=C.GRIPPER_MIT_KP,kd=C.GRIPPER_MIT_KD,ki=C.GRIPPER_MIT_KI,
                           tau_max=np.array([C.GRIPPER_TMAX]),friction_comp=False)
        gc.reset([initial]);motor.ensure_mode(Mode.MIT,1000)
        motor.send_mit(float(np.clip(initial,lo,hi)),0.,C.GRIPPER_MIT_KP,C.GRIPPER_MIT_KD,0.)
        motor.enable();print('J7 enabled; arm J1–J6 untouched.',flush=True)
        for phase,target,duration in plan:
            print(f'{phase}: target {target:.6f} rad',flush=True)
            begin=time.monotonic();previous=begin;next_tick=begin;phase_rows=[]
            while time.monotonic()-begin<duration:
                now=time.monotonic();dt=max(.001,now-previous) if phase_rows else .02;previous=now
                if dt>.1:raise RuntimeError('Control loop stalled >100ms')
                ctrl.poll_feedback_once();st=motor.get_state()
                if st is None:raise RuntimeError('J7 feedback unavailable')
                pos,vel,tau=float(st.pos),float(st.vel),float(st.torq)
                if not np.all(np.isfinite([pos,vel,tau])):raise RuntimeError('Nonfinite feedback')
                if pos<C.GRIPPER_OPEN_RAD-.04 or pos>hi+.04:raise RuntimeError(f'Actual position outside calibration: {pos}')
                if abs(tau)>.7:raise RuntimeError(f'Feedback torque exceeds observation threshold: {tau} Nm')
                cmd=gc.step([target],[pos],dt,[vel]);g=float(np.clip(cmd.pos[0],lo,hi))
                motor.send_mit(g,0.,float(cmd.kp[0]),float(cmd.kd[0]),0.)
                row=dict(t_mono_ns=time.monotonic_ns(),phase=phase,phase_s=now-begin,g_meas=pos,g_cmd=g,g_vel=vel,g_tau=tau)
                rows.append(row);phase_rows.append(row)
                next_tick+=.02;delay=next_tick-time.monotonic()
                if delay>0:time.sleep(delay)
                else:next_tick=time.monotonic()
            tail=[r['g_meas'] for r in phase_rows if r['phase_s']>duration-.5]
            final=float(np.median(tail));print(f'{phase} measured tail={final:.6f}',flush=True)
            if abs(final-target)>.10:raise RuntimeError(f'Endpoint not reached: requested {target}, measured {final}')
            completed.append(dict(phase=phase,target_rad=target,tail_rad=final,
                                  min_rad=min(r['g_meas'] for r in phase_rows),max_rad=max(r['g_meas'] for r in phase_rows)))
    except (Exception,KeyboardInterrupt) as exc:
        reason=str(exc) or type(exc).__name__;print('Test stopped:',reason,flush=True)
    finally:
        if motor is not None:
            for _ in range(3):
                try:motor.disable()
                except Exception:pass
                time.sleep(.02)
            motor.close()
        ctrl.close();print('J7 disabled; serial closed.',flush=True)
        if rows:
            with prefix.with_suffix('.csv').open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        report=dict(open_rad=C.GRIPPER_OPEN_RAD,closed_rad=C.GRIPPER_CLOSED_RAD,open_command_rad=lo,
                    cycles_requested=args.cycles,completed_phases=completed,abort_reason=reason,
                    other_arm_motors_enabled=False,peak_abs_feedback_torque_nm=max((abs(r['g_tau']) for r in rows),default=0.),
                    telemetry=str(prefix.with_suffix('.csv')),operator_confirmation='pending')
        prefix.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
        print('Report:',prefix.with_suffix('.json'),flush=True)
    return int(reason is not None)


if __name__=='__main__':raise SystemExit(main())
