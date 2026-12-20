#!/usr/bin/env python3
"""Operator-observed, exclusive-owner calibration; never enables a fitted FF.

Standalone calibration, not training episodes. Raw samples are CSV, accepted
dwells JSON. SIGINT or a STOP file pauses into powered position hold. Completion
also holds indefinitely; RELEASE explicitly disables (the arm then loses support).
Motor feedback has no hardware timestamp: successful reads do not prove freshness.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time
from collections import deque

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from plan_static_identification import build_geometry, inspect_path

KP = np.full(6, 33.)
KD = np.array([5., 5., 5., 2., 2., 2.])
BIAS_LIMIT = np.array([18., 18., 18., 3.5, 3.5, 3.5])
TORQUE_LIMIT = np.array([24., 24., 24., 6., 6., 6.])
DT = .02


def atomic_json(path, obj):
    tmp = path.with_suffix('.writing')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def min_jerk(s):
    s = float(np.clip(s, 0, 1))
    return 10*s**3 - 15*s**4 + 6*s**5


def curve(a, b, elapsed, vmax=.03):
    # max f'=1.875, max |f''|<5.78; coordinated, zero endpoint v/a.
    distance = float(np.max(abs(b-a)))
    duration = max(2., 1.875*distance/vmax, np.sqrt(5.78*distance/.05))
    s = float(np.clip(elapsed/duration, 0, 1))
    vel = (b-a)*30*s*s*(1-s)**2/duration
    return a + (b-a)*min_jerk(s), vel, s >= 1


def hold_transfer(q, ref, vel, bias):
    # Preserve instantaneous commanded spring + velocity support, with v_des=0.
    return q.copy(), np.clip(KP*(ref-q) + KD*vel + bias, -TORQUE_LIMIT, TORQUE_LIMIT)


def settled(rows, target, now, seconds=1.5):
    recent = [r for r in rows if now-r[0] <= seconds+.05]
    if len(recent) < 40 or recent[-1][0]-recent[0][0] < seconds-.03:
        return False
    q = np.array([r[1] for r in recent]); v = np.array([r[2] for r in recent])
    return bool(np.max(abs(v)) < .04 and
                np.max(np.ptp(q, axis=0)) < np.radians(.15) and
                np.max(abs(np.median(q, axis=0)-target)) < np.radians(.5))


def stalled_axes(error, velocity, accumulated, dt):
    """Do not wind up support while a commanded joint stays stuck.

    This intentionally refuses collection where extra load compensation would
    be needed; it does not assume an immobile joint is safe to push harder.
    """
    stuck = (abs(error)>np.radians(.75)) & (abs(velocity)<.01)
    return np.where(stuck,accumulated+min(dt,.04),0.)


def route_for(start, proposal, local_trial=True):
    points = []
    trial = np.clip(start.copy(), C.ARM_LOWER, C.ARM_UPPER)
    trial[1:3] = np.radians([-6., -6.])
    if local_trial:points.append(dict(label='local_trial', target=trial.tolist(), collect=False))
    poses = list(enumerate(proposal['candidate_poses']))
    current = trial if local_trial else start.copy()
    while poses:
        choice = min(range(len(poses)), key=lambda i:np.max(abs(np.array(poses[i][1]['q_rad'])-current)))
        number, pose = poses.pop(choice); q = np.array(pose['q_rad'])
        for sign in [-1, 1]:
            approach = q.copy(); approach[1:3] += sign*np.radians(3.)
            points.append(dict(label=f'pose{number}_approach{sign:+d}', target=approach.tolist(), collect=False))
            points.append(dict(label=f'pose{number}_arrival{sign:+d}', target=q.tolist(), collect=True,
                               pose_id=number, requested_approach_sign=sign))
        current = q
    return points


def check_route(start, route, gripper):
    m,g = build_geometry()
    # At physical home the measured J2 zero offset is about +0.5 deg. Permit only
    # that measured initial offset while the reference moves monotonically inward.
    if np.any(start < C.ARM_LOWER-np.radians(1)) or np.any(start > C.ARM_UPPER+np.radians(1)):
        raise RuntimeError('Start beyond 1 degree tolerance of URDF limits')
    clipped = np.clip(start, C.ARM_LOWER, C.ARM_UPPER)
    report = inspect_path([clipped]+[np.array(p['target']) for p in route], m,g,gripper)
    if report['issues']:
        raise RuntimeError(f"Path rejected: {report['issues'][:5]}")
    return report


def assert_exclusive(port, stopped_owner=None):
    own = os.getpid(); device = str(Path(port).resolve())
    if stopped_owner is not None:
        state=(Path('/proc')/str(stopped_owner)/'status').read_text()
        if not any(line.startswith('State:') and 'T' in line.split()[1] for line in state.splitlines()):
            raise RuntimeError('Allowed previous serial owner must be stopped')
    for proc in Path('/proc').glob('[0-9]*'):
        if int(proc.name) == own: continue
        if stopped_owner is not None and int(proc.name)==stopped_owner:continue
        try:
            for fd in (proc/'fd').iterdir():
                try: target = str(fd.resolve())
                except OSError: continue
                if target == device: raise RuntimeError(f'Serial owned by PID {proc.name}')
        except (FileNotFoundError, PermissionError, ProcessLookupError): pass


class Sampler:
    def __init__(self, dev, output, start, route, mode='pos_vel'):
        self.dev,self.output,self.route=dev,output,route
        self.mode=mode
        self.motors=[dev._arm._motor_map[n] for n in C.ARM_JOINT_NAMES]
        self.ctrls=list(dev._arm._ctrl_map.values())
        self.q=start.copy();self.v=np.zeros(6);self.tau=np.zeros(6)
        self.ref=np.clip(start,C.ARM_LOWER,C.ARM_UPPER);self.vel=np.zeros(6);self.bias=np.zeros(6)
        self.paused=False;self.pause_reason=None;self.enabled=False;self.samples=[];self.rows=deque(maxlen=450)
        self.stalled_time=np.zeros(6)
        self.phase='initializing';self.index=0;self.last_status=0.
        self.last_tick=time.monotonic();self.next_tick=self.last_tick
        signal.signal(signal.SIGINT, lambda *_:self.pause('SIGINT'))
        signal.signal(signal.SIGTERM, lambda *_:self.pause('SIGTERM'))

    def read(self):
        # Bypass legacy wrappers that swallow send/read errors and substitute zeros.
        for m in self.motors:m.request_feedback()
        for c in self.ctrls:c.poll_feedback_once()
        states=[m.get_state() for m in self.motors]
        if any(s is None for s in states):raise RuntimeError('Missing arm feedback')
        q=np.array([s.pos for s in states]);v=np.array([s.vel for s in states]);tau=np.array([s.torq for s in states])
        if not np.isfinite(np.r_[q,v,tau]).all():raise RuntimeError('Nonfinite feedback')
        if any(s.status_code not in ([1] if self.enabled else [0,1]) for s in states):
            raise RuntimeError(f'Motor status changed: {[s.status_code for s in states]}')
        if any(max(s.t_mos,s.t_rotor)>60 for s in states):raise RuntimeError('Motor temperature >60 C')
        self.q,self.v,self.tau=q,v,tau

    def send(self):
        for i,m in enumerate(self.motors):
            if self.mode=='pos_vel':m.send_pos_vel(float(self.ref[i]),.03)
            else:m.send_mit(float(self.ref[i]),float(self.vel[i]),float(KP[i]),float(KD[i]),float(self.bias[i]))

    def pause(self, reason):
        if not self.paused:
            if self.mode=='pos_vel':self.ref=self.q.copy();self.bias=np.zeros(6)
            else:self.ref,self.bias=hold_transfer(self.q,self.ref,self.vel,self.bias)
            # reference may be at a measured zero offset, retain exact position
            # for a bumpless pause; never command a farther position.
            self.vel=np.zeros(6);self.paused=True;self.pause_reason=reason
            print('HOLD:',reason,flush=True)

    def status(self, force=False):
        now=time.monotonic()
        if force or now-self.last_status>=1:
            atomic_json(self.output/'status.json',dict(pid=os.getpid(),host_mono_ns=time.monotonic_ns(),
                phase=self.phase,waypoint=self.index,waypoints=len(self.route),paused=self.paused,
                reason=self.pause_reason,accepted_dwells=len(self.samples),q_deg=np.degrees(self.q).tolist(),
                ref_deg=np.degrees(self.ref).tolist(),vel=self.v.tolist(),tau=self.tau.tolist(),bias=self.bias.tolist(),
                motors_enabled=self.enabled,gripper_enabled=False,control_mode=self.mode))
            self.log.flush();self.last_status=now

    def tick(self, ref=None, vel=None, integrate=True):
        now=time.monotonic();dt=now-self.last_tick;self.last_tick=now
        try:self.read()
        except Exception as exc:
            self.pause(f'Feedback error: {exc}')
            # Retain the last measured position and support; never advance route
            # or synthesize accepted data when a request/read fails.
            self.send();self.status();time.sleep(DT)
            raise RuntimeError(self.pause_reason) from exc
        if (self.output/'STOP').exists():self.pause('STOP file')
        if dt>.1:self.pause(f'Control interval {dt:.3f}s >100ms')
        if abs(self.v).max()>.20:self.pause('Measured joint speed >0.20rad/s')
        if np.any(abs(self.tau)>TORQUE_LIMIT):self.pause('Measured torque peak above limit')
        if np.any(self.q < C.ARM_LOWER-np.radians(1)) or np.any(self.q > C.ARM_UPPER+np.radians(1)):
            self.pause('Measured joint limit exceeded')
        if not self.paused:
            if ref is not None:self.ref=np.clip(ref,C.ARM_LOWER,C.ARM_UPPER);self.vel=vel.copy()
            err=self.ref-self.q
            if np.max(abs(err))>np.radians(8):self.pause('Tracking error >8 degrees')
            else:
                self.stalled_time=stalled_axes(err,self.v,self.stalled_time,dt)
                if self.stalled_time.max()>.5:
                    self.pause('Joint stayed stuck with tracking error; refusing further preload')
                if self.paused:
                    self.send();self.status();time.sleep(DT)
                    raise RuntimeError(self.pause_reason)
                if integrate and self.mode=='mit':
                    # Calibration-only slow PI support. Freeze during measurement.
                    change=np.clip(8.*err*min(dt,.04),-.6*min(dt,.04),.6*min(dt,.04))
                    near_hi=self.q>C.ARM_UPPER-np.radians(2);near_lo=self.q<C.ARM_LOWER+np.radians(2)
                    change[(near_hi&(change>0))|(near_lo&(change<0))]=0
                    self.bias=np.clip(self.bias+change,-BIAS_LIMIT,BIAS_LIMIT)
                if self.mode=='mit':
                    total=KP*err+KD*(self.vel-self.v)+self.bias
                    if np.any(abs(total)>TORQUE_LIMIT):self.pause('Estimated commanded torque above limit')
        self.send()
        self.writer.writerow([time.monotonic_ns(),dt,self.phase,self.index,int(self.paused),*self.q,*self.v,*self.tau,*self.ref,*self.vel,*self.bias])
        self.rows.append((now,self.q.copy(),self.v.copy(),self.tau.copy()))
        self.status();self.next_tick+=DT
        delay=self.next_tick-time.monotonic()
        if delay>0:time.sleep(delay)
        else:self.next_tick=time.monotonic()
        if self.paused:raise RuntimeError(self.pause_reason)

    def run(self):
        from motorbridge import Mode
        with (self.output/'raw.csv').open('x',newline='') as self.log:
            self.writer=csv.writer(self.log)
            self.writer.writerow(['t_mono_ns','dt','phase','waypoint','paused']+[f'{p}{j}' for p in ['q','v','tau','ref','vref','bias'] for j in range(1,7)])
            try:
                planned_start=self.q.copy();self.read()
                if abs(self.q-planned_start).max()>np.radians(.5):
                    raise RuntimeError('Start pose changed after path check; refusing enable')
                if self.mode=='pos_vel':
                    if any(m.get_state().status_code!=0 for m in self.motors):
                        raise RuntimeError('Require disabled motors before POS_VEL parameter writes')
                    for jc,m in zip(self.dev._arm.arm._jcfgs,self.motors):
                        # Fail on any missing ACK/readback; do not use the group
                        # wrapper, which only prints some configuration errors.
                        for register,value in [(25,jc.vel_kp),(26,jc.vel_ki),(27,jc.pos_kp),(28,jc.pos_ki)]:
                            m.write_register_f32(register,float(value))
                            actual=m.get_register_f32(register,500)
                            if not np.isclose(actual,value,rtol=.01,atol=.00001):
                                raise RuntimeError(f'{jc.name} register{register} mismatch: {actual} !={value}')
                        m.ensure_mode(Mode.POS_VEL,1000)
                else:
                    for m in self.motors:m.ensure_mode(Mode.MIT,1000)
                self.read();self.ref=np.clip(self.q,C.ARM_LOWER,C.ARM_UPPER)
                self.send()
                for m in self.motors:m.enable()
                self.enabled=True
                self.last_tick=self.next_tick=time.monotonic()
                self.phase='awaiting_hands_off'
                print('ENABLED AT CURRENT POSITION. Waiting for ARM file after operator releases support.',flush=True)
                while not (self.output/'ARM').exists():self.tick(self.ref.copy(),np.zeros(6),integrate=False)
                self.phase='current_position_baseline';begin=time.monotonic()
                while time.monotonic()-begin<5:self.tick(self.ref.copy(),np.zeros(6),integrate=False)
                for self.index,point in enumerate(self.route):
                    self.phase=point['label'];target=np.array(point['target']);a=self.ref.copy();begin=time.monotonic()
                    print('MOVE',self.index+1,'/',len(self.route),self.phase,'deg',np.degrees(target).round(1).tolist(),flush=True)
                    while True:
                        ref,vel,done=curve(a,target,time.monotonic()-begin)
                        self.tick(ref,vel)
                        if done:break
                    self.phase=point['label']+'_settle';begin=time.monotonic();self.rows.clear()
                    while not settled(self.rows,target,time.monotonic()):
                        self.tick(target,np.zeros(6))
                        if time.monotonic()-begin>45:raise RuntimeError('Did not settle within45s; no sample accepted')
                    if point['collect']:
                        self.phase=point['label']+'_measure';self.rows.clear();begin=time.monotonic();measured=[]
                        while time.monotonic()-begin<5.:
                            self.tick(target,np.zeros(6),integrate=False)
                            measured.append((self.q.copy(),self.v.copy(),self.tau.copy()))
                        q=np.array([x[0] for x in measured]);v=np.array([x[1] for x in measured]);tau=np.array([x[2] for x in measured])
                        span=np.degrees(np.ptp(q,axis=0));std=tau.std(axis=0)
                        if span.max()>.3 or abs(v).max()>.04 or std.max()>.35:
                            raise RuntimeError(f'Unstable dwell: span={span.tolist()}, torque std={std.tolist()}')
                        self.samples.append(dict(pose_id=point['pose_id'],requested_approach_sign=point['requested_approach_sign'],
                            q=np.median(q,axis=0).tolist(),tau=np.median(tau,axis=0).tolist(),q_span_deg=span.tolist(),tau_std=std.tolist(),
                            samples=len(q),duration_s=time.monotonic()-begin))
                        atomic_json(self.output/'dwells.json',self.samples)
                        print('ACCEPTED',len(self.samples),'dwell; tau',np.median(tau,axis=0).round(3).tolist(),flush=True)
                self.phase='completed_hold';self.pause('Sampling complete; powered hold, no auto disable')
            except BaseException as exc:
                self.phase='aborted_hold';self.pause(str(exc) or type(exc).__name__)
            self.status(force=True)
            # Stay alive to preserve load support; no automatic return or disable.
            while not (self.output/'RELEASE').exists():
                try:self.tick(integrate=False)
                except Exception as exc:
                    if str(exc)!=self.pause_reason:
                        print('Hold feedback/send error:',exc,flush=True);time.sleep(.02)
            for m in self.motors:m.disable()
            self.enabled=False;self.phase='released';self.status(force=True)
        self.dev.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--proposal',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--execute',action='store_true')
    ap.add_argument('--mode',choices=['pos_vel','mit'],default='mit')
    ap.add_argument('--local-trial',action='store_true')
    ap.add_argument('--start-deg',nargs=6,type=float,default=[.73,.54,-1.52,-.32,.58,0.])
    args=ap.parse_args()
    if args.execute:
        raise RuntimeError('Retired custom sampler: extra PI is not the current controller. Use sample_current_mit.py; no hardware opened.')
    args.output.mkdir(parents=True,exist_ok=True)
    proposal=json.loads(args.proposal.read_text())
    if args.execute:
        assert_exclusive(C.DEFAULT_ARM_PORT)
        from rebot_b601_teleop.interface import RebotB601DMInterface
        dev=RebotB601DMInterface(port=C.DEFAULT_ARM_PORT,control_mode=args.mode,engage_gripper_motor=False)
        dev.connect()
        for _ in range(8):q,v,tau=dev.read_state();time.sleep(.02)
        start=q[:6];gripper=float(C.gripper_motor_rad_to_travel(q[6]))
    else:start=np.radians(args.start_deg);gripper=.05
    route=route_for(start,proposal,local_trial=args.local_trial);report=check_route(start,route,gripper)
    atomic_json(args.output/'plan.json',dict(start_rad=start.tolist(),route=route,geometry=report,
        urdf_sha256=hashlib.sha256(Path(C.DEFAULT_URDF_PATH).read_bytes()).hexdigest(),
        vmax=.03,amax=.05,control_mode=args.mode,
        kp=KP.tolist() if args.mode=='mit' else None,kd=KD.tolist() if args.mode=='mit' else None,
        calibration_only_bias_rate_nm_s=.6 if args.mode=='mit' else 0.,
        hardware_execute=args.execute,external_obstacles_checked=False,
        note='Operator-observed motion; no gripper commands; no fitted feedforward; no runtime parameters changed.'))
    print('PATH PASS',report['checked_samples'],'samples; TCP minimum z',round(report['minimum_tcp_z_m'],3),flush=True)
    if args.execute:Sampler(dev,args.output,start,route,mode=args.mode).run()


if __name__=='__main__':main()
