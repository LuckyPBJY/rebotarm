#!/usr/bin/env python3
"""Staged MIT-owner handoff and one J3 lift; no mode/gain/enable/disable writes.

Only for an already enabled, stationary, low-output home hold. The new interface,
model and route are prepared first. Old Python owner exits without its disabling
teardown; the new owner immediately repeats the exact last MIT command. If mode,
enable or timing checks fail, no movement is started. This is not a gravity fit.
"""
import argparse,csv,json,os,signal,sys,time
from pathlib import Path
import numpy as np,pinocchio as pin
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.interface import RebotB601DMInterface
from sample_current_mit import Run,current_controller
from plan_static_identification import build_geometry,inspect_path
from collect_static_support import atomic_json


def snapshot(path,loaded=False):
    with path.open() as f:rows=list(csv.DictReader(f))
    row=rows[-2]
    if (time.monotonic_ns()-int(row['t_mono_ns']))/1e9>2:raise RuntimeError('Stale previous-owner snapshot')
    def vec(prefix):return np.array([float(row[f'{prefix}{j}']) for j in range(1,7)])
    if abs(vec('v')).max()>.01 or abs(vec('vref')).max()>1e-7:raise RuntimeError('Previous owner must be stationary')
    if not np.all(vec('status')==1):raise RuntimeError('All arm motors must already be enabled')
    effective=33*(vec('ref')-vec('q'))+np.array([5,5,5,2,2,2])*(vec('vref')-vec('v'))+vec('ff')
    bounds=[4.,14.,12.,4.,4.,2.] if loaded else [1.,.5,.5,.5,.5,.5]
    if np.any(abs(effective)>bounds):raise RuntimeError('Previous support exceeds staged-handoff bounds')
    return row,vec


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--old-pid',type=int,required=True)
    ap.add_argument('--old-directory',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--camera-directory',type=Path,required=True);ap.add_argument('--execute',action='store_true')
    ap.add_argument('--interactive',action='store_true');ap.add_argument('--loaded-handoff',action='store_true')
    ap.add_argument('--return-zero',action='store_true');a=ap.parse_args()
    # Interactive positioning keeps the current measured load support for
    # small calibration moves; it is not the unchanged-following baseline.
    a.output.mkdir(parents=True,exist_ok=True)
    row,vec=snapshot(a.old_directory/'raw.csv',loaded=a.loaded_handoff);q=vec('q');ref=vec('ref');ff=vec('ff')
    model,geometry=build_geometry();data=model.createData();gd=geometry.createData();fid=model.getFrameId('gripper_tcp')
    target=np.zeros(6) if a.return_zero else q.copy()
    if not a.return_zero:target[2]=np.radians(-25.)
    report=inspect_path([q,target],model,geometry)
    if report['issues'] or report['minimum_tcp_z_m']<.18:raise RuntimeError('J3-only lift route rejected')
    route=[dict(label='return_zero' if a.return_zero else 'J3_lift_reference',target=target.tolist(),collect=True,pose_id=0,direction=-1,diagnostic=True)]
    previous=dict(q_deg=np.degrees(q).tolist(),ref_deg=np.degrees(ref).tolist(),bias=ff.tolist())
    atomic_json(a.output/'plan.json',dict(geometry=report,start_deg=np.degrees(q).tolist(),target_reference_deg=np.degrees(target).tolist(),
        physical_goal_j3_deg=-10,parameters=current_controller()[1],no_gripper_commands=True,
        no_fitted_feedforward=True,reference_error_observation_limit_deg=20,
        note='Safety observation bound differs from tiny-probe tool; gains, shaper, friction and support law unchanged.'))
    if not a.execute:print('OFFLINE PATH PASS',report);return
    argv=(Path('/proc')/str(a.old_pid)/'cmdline').read_bytes().split(b'\0')
    if not any(Path(x.decode(errors='replace')).name in ['sample_current_mit.py','start_guarded_positioning.py'] for x in argv if x):raise RuntimeError('Unexpected owner')
    cam=json.loads((a.camera_directory/'camera.json').read_text())
    if time.monotonic_ns()-cam['host_mono_ns']>2_000_000_000:raise RuntimeError('No fresh observing camera')
    # Imports, YAML, model and path are ready before ownership changes.
    from motorbridge.abi import get_abi
    get_abi()
    dev=RebotB601DMInterface(port=C.DEFAULT_ARM_PORT,control_mode='mit',engage_gripper_motor=False)
    row,vec=snapshot(a.old_directory/'raw.csv',loaded=a.loaded_handoff);q=vec('q');ref=vec('ref');ff=vec('ff')
    previous=dict(q_deg=np.degrees(q).tolist(),ref_deg=np.degrees(ref).tolist(),bias=ff.tolist())
    begin=time.monotonic_ns();os.kill(a.old_pid,signal.SIGKILL)
    deadline=time.monotonic()+.3
    while True:
        try:dev._arm.connect();dev._connected=True;break
        except Exception:
            if time.monotonic()>deadline:raise
            time.sleep(.002)
    motors=[dev._arm._motor_map[n] for n in C.ARM_JOINT_NAMES]
    def repeat_previous():
        for j,m in enumerate(motors):m.send_mit(float(ref[j]),0.,33.,[20.,20.,20.,2.,2.,2.][j],float(ff[j]))
    repeat_previous();gap_ms=(time.monotonic_ns()-begin)/1e6
    atomic_json(a.output/'handoff.json',dict(first_command_gap_ms=gap_ms,mode_enable_disable_writes=False,old_pid=a.old_pid,new_pid=os.getpid()))
    print('Equivalent MIT command restored; handoff gap(ms)',round(gap_ms,3),flush=True)
    # Keep exact support while waiting for genuine feedback, without ever enabling.
    ready=False
    for _ in range(15):
        for m in motors:m.request_feedback()
        for c in dev._arm._ctrl_map.values():c.poll_feedback_once()
        states=[m.get_state() for m in motors]
        if all(s is not None and s.status_code==1 for s in states):ready=True;break
        repeat_previous();time.sleep(.01)
    if not ready:
        print('No confirmed enabled feedback. Retaining previous command; no trajectory.',flush=True)
        while True:repeat_previous();time.sleep(.02)
    actual=np.array([s.pos for s in states])
    if not a.return_zero:target[0:2]=actual[0:2];target[3:]=actual[3:]
    route[0]['target']=target.tolist()
    def guard(q,v,tau):
        cam=json.loads((a.camera_directory/'camera.json').read_text())
        if time.monotonic_ns()-cam['host_mono_ns']>2_000_000_000:return 'Observer camera stale'
        if abs(tau[2])>12:return 'J3 torque observation threshold12Nm'
        if q[2]<np.radians(-35):return 'J3 positioning corridor exceeded'
        full=np.r_[q,.05,-.05]
        pin.computeCollisions(model,data,geometry,gd,full,False)
        if any(r.isCollision() for r in gd.collisionResults):return 'Measured configuration self-collision check'
        pin.framesForwardKinematics(model,data,full)
        if data.oMf[fid].translation[2]<(.15 if a.return_zero else .18):return 'Measured TCP below positioning corridor'
        if not a.interactive and not a.return_zero and q[2]<=np.radians(-10):return 'First J3 lift goal reached; pause for camera inspection'
    run=Run(dev,a.output,actual,previous,[] if a.interactive else route,start_now=True,already_enabled=True,state_guard=guard,live_commands=a.interactive)
    def validate_command(start,target):
        r=inspect_path([start,target],model,geometry)
        if r['issues'] or r['minimum_tcp_z_m']<.18:raise ValueError('Live positioning path rejected')
    run.command_validator=validate_command
    run.tracking_error_limit_deg=20.
    if gap_ms>100:run.pause('Handoff gap >100ms; no movement permitted')
    run.run()


if __name__=='__main__':main()
