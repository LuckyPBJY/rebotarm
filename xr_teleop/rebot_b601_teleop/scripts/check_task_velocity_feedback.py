#!/usr/bin/env python3
"""Offline coupled feedback passivity, budget and joint-selection checks."""
import sys,unittest
from pathlib import Path
import numpy as np,pinocchio as pin
PACKAGE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(PACKAGE))
from rebot_b601_teleop import config as C
from rebot_b601_teleop.task_velocity_feedback import TaskVelocityFeedback
from rebot_b601_teleop.modal_velocity_feedback import ModalVelocityFeedback


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.model=pin.buildModelFromUrdf(C.DEFAULT_REAL_URDF_PATH)

    def test_zero_error_adds_no_torque_and_unselected_joints_are_zero(self):
        f=TaskVelocityFeedback(self.model);q=np.array([.1,-.2,-.2,.1,.1,.1]);v=np.ones(6)*.1
        f.prepare(q,v,.02);np.testing.assert_array_equal(f.torque(v),np.zeros(6))
        out=f.torque(-v);np.testing.assert_array_equal(out[[0,3,4,5]],np.zeros(4))

    def test_fresh_error_direction_is_dissipative_relative_to_reference(self):
        rng=np.random.default_rng(194)
        for _ in range(200):
            f=TaskVelocityFeedback(self.model);q=rng.uniform(-1.5,-.1,6);v=rng.uniform(-1.,1.,6);ref=rng.uniform(-.7,.7,6)
            f.prepare(q,v,.02);out=f.torque(ref)
            self.assertLessEqual(float((v-ref)@out),1e-12);self.assertLessEqual(max(abs(out)),2.+1e-12)

    def test_total_host_matrix_respects_mass_budget_under_period_jitter(self):
        rng=np.random.default_rng(255);data=self.model.createData()
        for _ in range(150):
            q=rng.uniform(-2.,-.05,6);v=rng.uniform(-.8,.8,6);dt=rng.uniform(.012,.045)
            modal=ModalVelocityFeedback(self.model);modal.prepare(q,v,np.ones(6)*33,np.array([20]*3+[2]*3),dt)
            f=TaskVelocityFeedback(self.model);f.prepare(q,v,dt,modal.matrix);self.assertIsNone(f.fault)
            mass=pin.crba(self.model,data,np.r_[q,0.,0.])[:3,:3].copy()
            residual=f.step_fraction*mass/dt+f.native_damping_fraction*5*np.eye(3)-modal.matrix-f.matrix
            self.assertGreaterEqual(np.linalg.eigvalsh(residual).min(),-1e-9)

    def test_sampled_native_pd_stability_with_coupled_damping_and_one_frame_delay(self):
        from scipy.linalg import expm
        rng=np.random.default_rng(394);data=self.model.createData()
        for _ in range(50):
            q=rng.uniform(-2.,-.05,6);v=np.zeros(6);dt=rng.uniform(.012,.04)
            modal=ModalVelocityFeedback(self.model);modal.prepare(q,v,np.ones(6)*33,np.array([20]*3+[2]*3),dt)
            f=TaskVelocityFeedback(self.model);f.prepare(q,v,dt,modal.matrix);self.assertIsNone(f.fault)
            damping=modal.matrix+f.matrix
            nominal=pin.crba(self.model,data,np.r_[q,0.,0.])[:3,:3].copy()
            for mass_scale in [.5,1.,2.,4.]:
                inverse=np.linalg.inv(nominal*mass_scale)
                a=np.block([[np.zeros((3,3)),np.eye(3)],[-33*inverse,-5*inverse]])
                b=np.r_[np.zeros((3,3)),inverse]
                block=expm(np.block([[a,b],[np.zeros((3,9))]])*dt);ad=block[:6,:6];bd=block[:6,6:]
                output=np.c_[np.zeros((3,3)),np.eye(3)]
                for transition in [ad-bd@damping@output,np.block([[ad,-bd@damping],[output,np.zeros((3,3))]])]:
                    self.assertLess(max(abs(np.linalg.eigvals(transition))),1.+1e-10)

    def test_lagging_j3_receives_help_and_fast_j2_is_braked(self):
        q=np.array([.1,-.05,-.05,.1,.1,.1]);ref=np.array([0.,-.5,-.5,0,0,0]);actual=ref.copy();actual[2]=0.
        f=TaskVelocityFeedback(self.model);f.prepare(q,actual,.02);out=f.torque(ref)
        self.assertGreater(out[1],0.);self.assertLess(out[2],0.)

    def test_invalid_state_latches_fault_and_reset_clears_it(self):
        f=TaskVelocityFeedback(self.model);q=np.full(6,-.1)
        f.prepare(q,np.full(6,np.nan),.02);self.assertIsNotNone(f.fault)
        np.testing.assert_array_equal(f.torque(np.zeros(6)),np.zeros(6))
        f.reset();f.prepare(q,np.zeros(6),.02);self.assertIsNone(f.fault)


if __name__=='__main__':unittest.main(verbosity=2)
