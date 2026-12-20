#!/usr/bin/env python3
"""Offline endpoint regression using fake motor groups. Never opens a serial port."""
from pathlib import Path
from types import SimpleNamespace
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.interface import RebotB601DMInterface
from rebot_b601_teleop.joint_controller import JointController


def fake_interface():
    sent=[]
    gripper=SimpleNamespace(num_joints=1,send_mit=lambda *args:sent.append(args))
    dev=object.__new__(RebotB601DMInterface)
    dev._enabled=True;dev.engage_gripper_motor=True;dev.control_mode='mit'
    dev.gripper_limits=(C.GRIPPER_COMMAND_MIN_RAD,C.GRIPPER_COMMAND_MAX_RAD)
    dev._gripper_last_cmd=None
    dev._arm=SimpleNamespace(arm=SimpleNamespace(send_mit=lambda *args:None),gripper=gripper)
    return dev,sent


def send(dev,position,gains):
    dev.send_mit(np.zeros(6),np.zeros(6),np.ones(6),np.ones(6),np.zeros(6),
                 np.array([position]),gripper_gains=gains)


class EndpointTests(unittest.TestCase):
    def test_restart_seeds_gripper_before_first_command(self):
        from rebot_b601_teleop.hardware_controller import RebotB601DMHardwareController as HC
        # Invoke production startup with fake hardware; no serial/XR construction.
        for start in (C.GRIPPER_COMMAND_MIN_RAD,
                      (C.GRIPPER_COMMAND_MIN_RAD+C.GRIPPER_COMMAND_MAX_RAD)/2,
                      C.GRIPPER_COMMAND_MAX_RAD):
            arm=JointController(6,friction_comp=False)
            grip=JointController(1,vmax=C.GRIPPER_VMAX,amax=C.GRIPPER_AMAX,
                jmax=C.GRIPPER_JMAX,omega=C.GRIPPER_OMEGA,
                kp=C.GRIPPER_MIT_KP,kd=C.GRIPPER_MIT_KD,ki=0,friction_comp=False,
                tau_max=np.array([C.GRIPPER_TMAX]))
            pos=np.r_[np.zeros(6),start]
            fake=SimpleNamespace(joint_controller=arm,gripper_controller=grip,
                robot=SimpleNamespace(enable=lambda **kw:None,
                    read_state=lambda:(pos.copy(),np.zeros(7),np.zeros(7))),
                shaper_vmax=.6,max_joint_step_rad=.1,enable_shaping=True,
                _sync_shaper=lambda q:None,_reset_gripper_stall=lambda:None)
            HC._start_hardware(fake)
            np.testing.assert_array_equal(grip.shaper.p,[start])
            for target in (C.GRIPPER_COMMAND_MIN_RAD,C.GRIPPER_COMMAND_MAX_RAD):
                grip.reset([start])
                cmd=grip.step([target],[start],.02,[0.])
                self.assertLessEqual(abs(cmd.pos[0]-start),C.GRIPPER_VMAX*.02+1e-9)

    def test_outward_torque_cannot_bypass_open_boundary(self):
        dev,sent=fake_interface()
        for pos in [C.GRIPPER_OPEN_RAD-1,C.GRIPPER_OPEN_RAD,C.GRIPPER_COMMAND_MIN_RAD]:
            send(dev,pos,(0.,.5,-.6))
            p,v,kp,kd,tau=sent[-1]
            self.assertAlmostEqual(p[0],C.GRIPPER_COMMAND_MIN_RAD)
            self.assertEqual(tau[0],0.)
            self.assertGreaterEqual(kp[0],C.GRIPPER_MIT_KP)
            self.assertGreaterEqual(kd[0],C.GRIPPER_MIT_KD)
            self.assertGreater(p[0],C.GRIPPER_OPEN_RAD)

    def test_closing_contact_and_unclipped_logging(self):
        dev,sent=fake_interface()
        send(dev,-1.,(0.,.5,.6))
        self.assertEqual(sent[-1][2][0],0.)
        self.assertEqual(sent[-1][4][0],.6)
        send(dev,-100.,(20.,1.5,0.))
        self.assertEqual(dev.last_gripper_command[0],sent[-1][0][0])
        copy=dev.last_gripper_command;copy[0]=100
        self.assertEqual(dev.last_gripper_command[0],C.GRIPPER_COMMAND_MIN_RAD)

    def test_no_unidentified_arm_friction_at_open_endpoint(self):
        jc=JointController(1,vmax=C.GRIPPER_VMAX,amax=C.GRIPPER_AMAX,
            jmax=C.GRIPPER_JMAX,omega=C.GRIPPER_OMEGA,substeps=C.GRIPPER_SUBSTEPS,
            kp=C.GRIPPER_MIT_KP,kd=C.GRIPPER_MIT_KD,ki=C.GRIPPER_MIT_KI,
            tau_max=np.array([C.GRIPPER_TMAX]),friction_comp=False)
        lo=C.GRIPPER_COMMAND_MIN_RAD
        jc.reset([lo])
        for _ in range(100):
            # Simulate measured overshoot: the controller must not apply any
            # negative feedforward opposing the position loop's restoring torque.
            cmd=jc.step([lo],[C.GRIPPER_OPEN_RAD-.01],.02,[-.02])
            self.assertEqual(cmd.tau[0],0.)
            self.assertGreater(cmd.kp[0]*(cmd.pos[0]-C.GRIPPER_OPEN_RAD+.01),0.)


if __name__=='__main__':unittest.main(verbosity=2)
