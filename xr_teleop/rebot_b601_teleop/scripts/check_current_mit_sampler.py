#!/usr/bin/env python3
"""Offline sampling startup and unchanged-controller checks; no device API."""
from pathlib import Path
import io,csv
from types import SimpleNamespace
import tempfile
import numpy as np
from sample_current_mit import Run,current_controller,diagnostic_route
from rebot_b601_teleop import config as C


class Motor:
    def __init__(self,pos):self.status=0;self.pos=pos
    def request_feedback(self):pass
    def get_state(self):
        return SimpleNamespace(pos=self.pos,vel=0.,torq=0.,status_code=self.status,t_mos=25.,t_rotor=25.)


def main():
    q=np.radians([0.,-10.,-20.,0.,0.,0.]);motors=[Motor(x) for x in q]
    dev=SimpleNamespace(_arm=SimpleNamespace(_motor_map=dict(zip(C.ARM_JOINT_NAMES,motors)),_ctrl_map={}))
    with tempfile.TemporaryDirectory() as tmp:
        run=Run(dev,Path(tmp),q,None,diagnostic_route(q),start_now=True)
        assert not run.jc.integ.any() and not run.jc.hold_bias.any()
        assert np.allclose(run.command.pos,q)
        assert np.allclose(run.command.kp,33) and np.allclose(run.command.kd,[20]*3+[2]*3)
        assert np.allclose(run.jc.shaper.vmax,.6) and np.allclose(run.jc.shaper.amax,[1.5]*3+[1.25]*3)
        assert run.jc.gravity_ff_scale==0 and run.jc.hold_release_rate==1 and run.jc.dynamic_friction_rate==4
        run.enabled=True;motors[0].status=1;motors[1].status=1
        run.read();assert run.motor_status_codes==[1,1,0,0,0,0],'Mixed queued enable frames are pending, not a motion-ready state'
        for m in motors:m.status=1
        run.read();assert run.motor_status_codes==[1]*6
        run.enabled_confirmed=True;motors[-1].status=0
        try:run.read()
        except RuntimeError:pass
        else:raise AssertionError('Post-confirmation loss of enable must abort')
        run.pause('test');assert run.jc._holding and np.allclose(run.target,q)
        # A guard raised inside tick must not be overwritten by that tick's
        # pending target, including during retained-support calibration moves.
        for m in motors:m.status=1;m.send_mit=lambda *args:None
        run=Run(dev,Path(tmp),q,None,[],start_now=True,live_commands=True,state_guard=lambda *args:'test guard')
        run.log=io.StringIO();run.writer=csv.writer(run.log)
        try:run.tick(q+np.radians([0,0,-2,0,0,0]))
        except RuntimeError:pass
        else:raise AssertionError('Guard must stop tick')
        assert np.allclose(run.target,q) and np.allclose(run.command.pos,q)
    print('PASS: fresh startup uses zero bias/ki, original gains/shaper/friction, enables require all six ACKs, later enable loss aborts. No hardware API.')


if __name__=='__main__':main()
