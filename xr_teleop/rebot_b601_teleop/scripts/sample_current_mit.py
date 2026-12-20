#!/usr/bin/env python3
"""Sample the CURRENT real-arm JointController, without tuning its parameters.

Only target generation is automatic. No XR/IK test is implied. Relative nearby
targets start at a fresh measured pose. A previous powered-hold command can be
transferred algebraically across an operator-supported restart. No fitted FF.
STOP/SIGINT => existing enter_hold policy, never automatic motor disable.
RELEASE => operator-requested disable. ARM => operator has removed supporting hand.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,signal,sys,time
from pathlib import Path
from collections import deque
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.joint_controller import JointController
from collect_static_support import atomic_json,assert_exclusive,check_route,curve,settled

PROFILE=Path(__file__).resolve().parents[1]/'profiles/runtime_20261106_camera_startup_guard/tcp.json'


def current_controller():
    p=json.loads(PROFILE.read_text())['parameters']
    jc=JointController(6,vmax=p['shaper_vmax'],omega=p['shaper_omega'],
        kp=p['kp'],kd=p['kd_requested'],ki=p['ki'],
        amax=p['shaper_amax'],jmax=p['shaper_jmax'],smooth_velocity_limit=p['smooth_velocity_limit'],
        dynamic_friction_rate=p['dynamic_friction_rate_nm_s'],enable_hold_transfer=p['hold_transfer'],
        joint_lower=C.ARM_LOWER,joint_upper=C.ARM_UPPER)
    return jc,p


def local_route(q):
    points=[]
    for i,offset in enumerate([[-3,-3],[-7,-3],[-7,-7],[-3,-7]]):
        center=q.copy();center[1:3]+=np.radians(offset)
        for direction in [-1,1]:
            approach=center.copy();approach[1:3]+=direction*np.radians(1.)
            points += [dict(label=f'pose{i}_approach{direction:+d}',target=approach.tolist(),collect=False),
                       dict(label=f'pose{i}_arrival{direction:+d}',target=center.tolist(),collect=True,pose_id=i,direction=direction)]
    return points


def diagnostic_route(q):
    """Small single-axis probes, without assuming a static load is identified."""
    points=[]
    for axis in range(6):
        offsets=[-2.,0.] if axis in (1,2) else [-2.,2.,0.]
        for offset in offsets:
            target=q.copy();target[axis]+=np.radians(offset)
            target=np.clip(target,C.ARM_LOWER,C.ARM_UPPER)
            points.append(dict(label=f'J{axis+1}_{offset:+.0f}deg',target=target.tolist(),
                               collect=True,pose_id=axis,direction=int(np.sign(offset)),diagnostic=True))
    return points


def equivalent_support(previous,q):
    # Previous sampler's effective gains were 33 and [5,5,5,2,2,2], v_des=0.
    return 33.*(np.radians(previous['ref_deg'])-q)+np.array(previous['bias'])


class Run:
    def __init__(self,dev,output,start,previous,route,start_now=False,takeover_pid=None,already_enabled=False,state_guard=None,live_commands=False):
        self.dev,self.output,self.route=dev,output,route
        self.motors=[dev._arm._motor_map[n] for n in C.ARM_JOINT_NAMES]
        self.ctrls=list(dev._arm._ctrl_map.values());self.jc,self.params=current_controller()
        self.q=start.copy();self.v=np.zeros(6);self.tau=np.zeros(6);self.target=start.copy()
        self.jc.reset(start)
        if previous is not None:
            if abs(start-np.radians(previous['q_deg'])).max()>np.radians(1.):
                raise RuntimeError('Start moved >1 degree since previous hold; refusing to reuse its support')
            support=equivalent_support(previous,start)
            if np.any(abs(support)>self.jc.hold_bias_limit):raise RuntimeError('Transferred support outside existing bounds')
            self.jc.hold_bias=support.copy()
        self.jc.enter_hold(start);self.start_now=start_now
        self.takeover_pid=takeover_pid
        self.already_enabled=already_enabled;self.state_guard=state_guard;self.tracking_error_limit_deg=5.
        self.live_commands=live_commands;self.last_live_id=None;self.command_validator=None
        self.command=self.jc.step(start,start,.02,np.zeros(6))
        self.pause_reason=None;self.phase='initializing';self.index=-1;self.samples=[];self.history=deque(maxlen=400)
        self.enabled=False;self.enabled_confirmed=False;self.motor_status_codes=[0]*6
        self.last_status=0.;self.last_tick=self.next_tick=time.monotonic()
        signal.signal(signal.SIGINT,lambda *_:self.pause('SIGINT'))
        signal.signal(signal.SIGTERM,lambda *_:self.pause('SIGTERM'))

    def read(self):
        for m in self.motors:m.request_feedback()
        for c in self.ctrls:c.poll_feedback_once()
        s=[m.get_state() for m in self.motors]
        if any(x is None for x in s):raise RuntimeError('Missing feedback')
        q=np.array([x.pos for x in s]);v=np.array([x.vel for x in s]);tau=np.array([x.torq for x in s])
        if not np.isfinite(np.r_[q,v,tau]).all():raise RuntimeError('Nonfinite feedback')
        self.motor_status_codes=[x.status_code for x in s]
        allowed=[1] if self.enabled_confirmed else [0,1]
        if any(x.status_code not in allowed for x in s):raise RuntimeError(f'Motor statuses {self.motor_status_codes}')
        if any(max(x.t_mos,x.t_rotor)>60 for x in s):raise RuntimeError('Motor temperature >60C')
        self.q,self.v,self.tau=q,v,tau

    def send(self):
        c=self.command
        for i,m in enumerate(self.motors):
            m.send_mit(float(c.pos[i]),float(c.vel[i]),float(c.kp[i]),float(c.kd[i]),float(c.tau[i]))

    def pause(self,reason):
        if self.pause_reason is None:
            if self.live_commands:
                # Calibration-only retargeting can retain a supporting hold.
                # Force a fresh stop handoff so desired velocity is removed.
                self.jc._holding=False
            self.pause_reason=reason;self.jc.enter_hold(self.q);self.jc.set_tracking_motion(False);self.target=self.q.copy()
            self.phase='aborted_hold';print('HOLD:',reason,flush=True)

    def status(self):
        if time.monotonic()-self.last_status>=1:
            atomic_json(self.output/'status.json',dict(pid=os.getpid(),host_mono_ns=time.monotonic_ns(),phase=self.phase,
                reason=self.pause_reason,waypoint=self.index,waypoints=len(self.route),accepted_dwells=len(self.samples),
                q_deg=np.degrees(self.q).tolist(),target_deg=np.degrees(self.target).tolist(),
                ref_deg=np.degrees(self.command.pos).tolist(),vel=self.v.tolist(),tau=self.tau.tolist(),
                hold_bias=self.jc.hold_bias.tolist(),integral=self.jc.integ.tolist(),
                motors_enabled=self.enabled,control_mode='mit',unchanged_profile=str(PROFILE)))
            self.log.flush();self.last_status=time.monotonic()

    def tick(self,target=None):
        now=time.monotonic();dt=now-self.last_tick;self.last_tick=now
        try:self.read()
        except Exception as exc:
            self.pause('Feedback error: '+str(exc));self.send();self.status();time.sleep(.02);raise RuntimeError(self.pause_reason)
        if (self.output/'STOP').exists():self.pause('STOP file')
        if dt>.1:self.pause(f'Control interval {dt:.3f}s >100ms')
        if abs(self.v).max()>.20:self.pause('Measured speed >0.20rad/s')
        if np.any(abs(self.tau)>np.array([24,24,24,6,6,6])):self.pause('Measured torque exceeds observation limit')
        if np.any(self.q<C.ARM_LOWER-np.radians(1)) or np.any(self.q>C.ARM_UPPER+np.radians(1)):
            self.pause('Measured joint limit exceeded')
        if not self.pause_reason:
            if self.state_guard:
                reason=self.state_guard(self.q,self.v,self.tau)
                if reason:self.pause(reason)
            if self.pause_reason is None and target is not None:self.target=target.copy()
            if self.pause_reason is None and abs(self.command.pos-self.q).max()>np.radians(self.tracking_error_limit_deg):self.pause('Reference tracking error above observation limit')
        self.command=self.jc.step(self.target,self.q,min(dt,.04),self.v)
        self.send()
        self.writer.writerow([time.monotonic_ns(),dt,self.phase,self.index,*self.q,*self.v,*self.tau,
             *self.target,*self.command.pos,*self.command.vel,*self.command.tau,*self.jc.hold_bias,
             *self.jc.integ,*self.jc._fric_static,*self.jc._fric_dynamic,*self.motor_status_codes])
        self.history.append((now,self.q.copy(),self.v.copy(),self.tau.copy()))
        self.status();self.next_tick+=.02;delay=self.next_tick-time.monotonic()
        if delay>0:time.sleep(delay)
        else:self.next_tick=time.monotonic()
        if self.pause_reason:raise RuntimeError(self.pause_reason)

    def run(self):
        from motorbridge import Mode
        with (self.output/'raw.csv').open('x',newline='') as self.log:
            self.writer=csv.writer(self.log)
            self.writer.writerow(['t_mono_ns','dt','phase','waypoint']+[f'{p}{j}' for p in ['q','v','tau','target','ref','vref','ff','hold_bias','integral','fric_static','fric_dynamic','status'] for j in range(1,7)])
            try:
                self.read()
                expected=1 if self.takeover_pid or self.already_enabled else 0
                if any(m.get_state().status_code!=expected for m in self.motors):raise RuntimeError(f'Expected motor status {expected} for startup')
                if self.already_enabled:
                    # Serial owner changed, actuator enable/mode did not.
                    self.read();self.send()
                elif self.takeover_pid:
                    for m in self.motors:
                        if m.get_register_u32(10,150)!=int(Mode.MIT):raise RuntimeError('Takeover requires unchanged MIT mode')
                    self.read();self.send()
                    # Old owner has been SIGSTOPped: only this process is sending.
                    # Terminate it after equivalent support is on the bus; its
                    # Python teardown must not disable the arm during transfer.
                    os.kill(self.takeover_pid,signal.SIGKILL)
                    print('TAKEOVER: previous paused owner retired; no enable/disable/mode writes.',flush=True)
                    self.takeover_pid=None
                else:
                    for m in self.motors:m.ensure_mode(Mode.MIT,1000)
                    self.read();self.send()
                    for m in self.motors:m.enable()
                self.enabled=True;self.last_tick=self.next_tick=time.monotonic();self.phase='confirming_enabled'
                confirm_deadline=time.monotonic()+1.
                while True:
                    self.tick()
                    if self.motor_status_codes==[1]*6:
                        self.enabled_confirmed=True;break
                    if time.monotonic()>confirm_deadline:raise RuntimeError(f'Enable confirmation timed out: {self.motor_status_codes}')
                self.phase='awaiting_hands_off'
                print('MIT enabled at current pose; original parameters; no added support integral.',flush=True)
                while not self.start_now and not (self.output/'ARM').exists():self.tick()
                self.phase='current_position_baseline';baseline=self.target.copy();begin=time.monotonic()
                while time.monotonic()-begin<5:self.tick(baseline)
                for self.index,point in enumerate(self.route):
                    self.phase=point['label'];target=np.array(point['target']);a=self.target.copy();begin=time.monotonic()
                    self.jc.resume_tracking(self.q);self.jc.set_tracking_motion(True)
                    print('MOVE',self.index+1,'/',len(self.route),self.phase,flush=True)
                    while True:
                        ref,_,done=curve(a,target,time.monotonic()-begin)
                        self.tick(ref)
                        if done:break
                    if point.get('diagnostic'):
                        self.phase=point['label']+'_diagnostic';begin=time.monotonic();records=[]
                        while time.monotonic()-begin<3.:
                            self.tick(target);records.append(np.r_[self.q,self.v,self.tau])
                        records=np.array(records);qmed=np.median(records[:,:6],axis=0)
                        self.samples.append(dict(pose_id=point['pose_id'],direction=point['direction'],
                            diagnostic_only=True,qualified_gravity_sample=False,
                            target=target.tolist(),q=qmed.tolist(),error_deg=np.degrees(target-qmed).tolist(),
                            q_span_deg=np.degrees(np.ptp(records[:,:6],axis=0)).tolist(),
                            tau=np.median(records[:,12:],axis=0).tolist(),tau_std=records[:,12:].std(axis=0).tolist(),
                            duration_s=time.monotonic()-begin,samples=len(records)))
                        atomic_json(self.output/'dwells.json',self.samples)
                        print('DIAGNOSTIC',len(self.samples),'error deg',np.degrees(target-qmed).round(2).tolist(),flush=True)
                        continue
                    self.phase=point['label']+'_settle';self.history.clear();begin=time.monotonic()
                    while not settled(self.history,target,time.monotonic()):
                        self.tick(target)
                        if time.monotonic()-begin>15:raise RuntimeError('Current controller did not settle; no force increment or gain change')
                    if point['collect']:
                        self.phase=point['label']+'_measure';begin=time.monotonic();records=[]
                        while time.monotonic()-begin<5:
                            self.tick(target);records.append(np.r_[self.q,self.v,self.tau])
                        records=np.array(records)
                        if np.degrees(np.ptp(records[:,:6],axis=0)).max()>.3 or abs(records[:,6:12]).max()>.04:
                            raise RuntimeError('Dwell unstable, rejected')
                        self.samples.append(dict(pose_id=point['pose_id'],direction=point['direction'],
                            q=np.median(records[:,:6],axis=0).tolist(),tau=np.median(records[:,12:],axis=0).tolist(),
                            tau_std=records[:,12:].std(axis=0).tolist(),duration_s=time.monotonic()-begin,samples=len(records)))
                        atomic_json(self.output/'dwells.json',self.samples);print('ACCEPTED',len(self.samples),flush=True)
                self.pause('Sampling complete; powered hold')
                self.phase='completed_hold'
            except BaseException as exc:
                if self.takeover_pid:
                    # No new trajectory has begun. Return control to the old
                    # powered hold without invoking a disconnect/disable handler.
                    print('TAKEOVER FAILED:',exc,'; restoring previous owner',flush=True)
                    os.kill(self.takeover_pid,signal.SIGCONT);self.log.flush();sys.stdout.flush();os._exit(1)
                self.pause(str(exc) or type(exc).__name__)
            while not (self.output/'RELEASE').exists():
                if self.live_commands and (self.output/'next_target.json').exists():
                    try:
                        message=json.loads((self.output/'next_target.json').read_text())
                        if message['id']!=self.last_live_id:
                            self.last_live_id=message['id'];goal=np.array(message['target_rad'],dtype=float)
                            if goal.shape!=(6,) or not np.isfinite(goal).all():raise ValueError('Bad live target')
                            if np.any(goal<C.ARM_LOWER) or np.any(goal>C.ARM_UPPER):raise ValueError('Live target outside limits')
                            if abs(goal-self.q).max()>np.radians(3.1):raise ValueError('Live increment >3.1deg')
                            if (self.output/'STOP').exists():raise ValueError('STOP file remains present')
                            if self.command_validator:self.command_validator(self.q,goal)
                            self.pause_reason=None;self.phase='live_'+str(message['id']);self.jc.set_tracking_motion(False)
                            # Local calibration aid only: existing load support
                            # is retained; no new integral or model is added.
                            self.jc._awaiting_tracking_motion=False
                            origin=self.target.copy();begin=time.monotonic()
                            while True:
                                desired,_,done=curve(origin,goal,time.monotonic()-begin,vmax=.01)
                                self.tick(desired)
                                if done:break
                            begin=time.monotonic()
                            while time.monotonic()-begin<2:self.tick(goal)
                            self.pause('Live positioning step complete; inspect camera')
                            atomic_json(self.output/'live_result.json',dict(id=message['id'],q_deg=np.degrees(self.q).tolist(),reason=self.pause_reason))
                    except Exception as exc:
                        self.pause(str(exc));print('LIVE STEP:',exc,flush=True)
                        atomic_json(self.output/'live_result.json',dict(id=self.last_live_id,q_deg=np.degrees(self.q).tolist(),reason=str(exc)))
                try:self.tick()
                except Exception as exc:
                    if str(exc)!=self.pause_reason:print('Hold error:',exc,flush=True);time.sleep(.02)
            for m in self.motors:m.disable()
            self.enabled=False;self.phase='released';self.status()
        self.dev.close()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--previous-status',type=Path);ap.add_argument('--execute',action='store_true')
    ap.add_argument('--takeover-pid',type=int)
    ap.add_argument('--diagnostic',action='store_true');ap.add_argument('--start-now',action='store_true')
    ap.add_argument('--start-deg',type=float,nargs=6,default=[2.24,-.56,-1.45,-.47,.16,3.42]);args=ap.parse_args()
    if args.takeover_pid:
        raise RuntimeError('Warm serial takeover is unsupported: this adapter enforces exclusive open. No process or motor state changed.')
    previous=json.loads(args.previous_status.read_text()) if args.previous_status else None
    start=np.radians(previous['q_deg'] if previous else args.start_deg);gripper=.05
    args.output.mkdir(parents=True,exist_ok=True)
    stopped_owner=None;prechecked_geometry=None;preview_start=start.copy()
    if args.takeover_pid:
        if not args.execute or previous is None or previous.get('pid')!=args.takeover_pid:
            raise RuntimeError('Takeover requires an exact previous-owner snapshot and --execute')
        argv=(Path('/proc')/str(args.takeover_pid)/'cmdline').read_bytes().split(b'\0')
        if not any(Path(x.decode(errors='replace')).name=='sample_current_mit.py' for x in argv if x):
            raise RuntimeError('Takeover owner is not this sampler')
        # Build/check geometry before stopping the current command owner.
        prechecked_geometry=check_route(start,diagnostic_route(start) if args.diagnostic else local_route(start),gripper)
        current_controller()
        os.kill(args.takeover_pid,signal.SIGSTOP);stopped_owner=args.takeover_pid
    if args.execute:
        try:
            assert_exclusive(C.DEFAULT_ARM_PORT,stopped_owner=stopped_owner)
            from rebot_b601_teleop.interface import RebotB601DMInterface
            dev=RebotB601DMInterface(port=C.DEFAULT_ARM_PORT,control_mode='mit',engage_gripper_motor=False);dev.connect()
            for _ in range(8):q,v,tau=dev.read_state();time.sleep(.02)
            start=q[:6];gripper=float(C.gripper_motor_rad_to_travel(q[6]))
        except BaseException as exc:
            if stopped_owner:
                print('Takeover setup failed:',exc,flush=True);os.kill(stopped_owner,signal.SIGCONT);os._exit(1)
            raise
    route=diagnostic_route(start) if args.diagnostic else local_route(start)
    try:
        # Equivalent current support is sent before any further geometry work
        # during a warm takeover. Fresh offset <=1deg is checked by Run.
        runner=Run(dev,args.output,start,previous,route,start_now=args.start_now,takeover_pid=stopped_owner) if args.execute else None
        if stopped_owner:
            if abs(start-preview_start).max()>np.radians(.05):raise RuntimeError('Warm takeover pose changed >0.05deg after path preview')
            if abs(runner.v).max()>.01:raise RuntimeError('Warm takeover requires stationary arm')
            runner.read();runner.send()
        geometry=prechecked_geometry if stopped_owner else check_route(start,route,gripper)
        jc,p=current_controller()
    except BaseException as exc:
        if stopped_owner:
            print('Takeover validation failed:',exc,flush=True);os.kill(stopped_owner,signal.SIGCONT);os._exit(1)
        raise
    atomic_json(args.output/'plan.json',dict(start_rad=start.tolist(),route=route,geometry=geometry,parameters=p,
        profile=str(PROFILE),profile_sha256=hashlib.sha256(PROFILE.read_bytes()).hexdigest(),
        controller_sha256=hashlib.sha256(Path(sys.modules[JointController.__module__].__file__).read_bytes()).hexdigest(),
        target_generator_vmax=.03,control_parameters_changed=False,external_integrator_added=False,
        no_return_to_zero=True,diagnostic_only=args.diagnostic,
        initial_support_source='Previous hold algebraic transfer' if previous else 'Fresh reset: ki0, gravity0, bias0, original startup',
        limitations=['No XR/IK test. Only the original JointController and motor tracking are exercised.',
                    'Hardware feedback has no per-motor timestamps. Geometry check does not cover external objects.']))
    print('PATH PASS',geometry['checked_samples'],'samples; existing MIT parameters retained.',flush=True)
    if args.execute:runner.run()


if __name__=='__main__':main()
