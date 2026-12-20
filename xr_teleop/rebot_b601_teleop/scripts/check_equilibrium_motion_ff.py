#!/usr/bin/env python3
"""Offline preload feedforward capture, expiry and stop contracts."""
import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.equilibrium_motion_ff import EquilibriumMotionFeedforward

Q=np.array([.1,-1.,-1.,.1,.1,.1]);ZERO=np.zeros(6);KP=np.ones(6)*33

class Tests(unittest.TestCase):
    def test_capture_requires_settled_command_and_observation(self):
        for velocity in [np.zeros(6),np.ones(6)*.05]:
            f=EquilibriumMotionFeedforward()
            for _ in range(20):f.observe(Q,ZERO,Q,velocity,np.ones(6),KP,.02)
            self.assertEqual(f.valid,not np.any(velocity))
        f=EquilibriumMotionFeedforward()
        for _ in range(30):f.observe(Q,np.ones(6)*.001,Q,ZERO,np.ones(6),KP,.02)
        self.assertFalse(f.valid)

    def test_static_reference_is_force_identical_and_only_opposing_j3_is_assisted(self):
        f=EquilibriumMotionFeedforward();f.capture(Q,np.ones(6),KP,Q)
        np.testing.assert_array_equal(f.torque(Q,ZERO,.02,Q),ZERO)
        np.testing.assert_array_equal(f.torque(Q,np.ones(6)*.2,.02,Q),ZERO)
        v=np.zeros(6);v[2]=-.1;p=Q.copy();p[2]-=.001
        out=f.torque(p,v,.02,Q);self.assertLess(out[2],0.)
        np.testing.assert_array_equal(out[[0,1,3,4,5]],np.zeros(5));self.assertLessEqual(abs(out[2]),.16)

    def test_credit_expires_and_cannot_resurrect_on_measured_return(self):
        f=EquilibriumMotionFeedforward();f.capture(Q,np.ones(6),KP,Q);v=np.zeros(6);v[2]=-.1
        p=Q.copy();p[2]-=.3;np.testing.assert_array_equal(f.torque(p,v,.02,p),ZERO)
        np.testing.assert_array_equal(f.torque(Q,v,.02,Q),ZERO)

    def test_reference_progress_cannot_spend_force_before_measured_breakaway(self):
        a,b=EquilibriumMotionFeedforward(),EquilibriumMotionFeedforward()
        for f in [a,b]:f.capture(Q,np.ones(6),KP,Q)
        v=np.zeros(6);v[2]=-.1;p=Q.copy();p[2]-=.005
        for _ in range(10):
            np.testing.assert_array_equal(a.torque(p,v,.02,Q),b.torque(p-.5,v,.02,Q))
        np.testing.assert_array_equal(a.torque(p,ZERO,.02,Q),ZERO)
        np.testing.assert_array_equal(a.torque(p,v,.02,Q),ZERO)

    def test_positive_position_slope_bounded_by_declared_stiffness(self):
        values=[];distances=np.linspace(.001,.17,500)
        v=np.zeros(6);v[2]=-.2
        for distance in distances:
            f=EquilibriumMotionFeedforward();f.capture(Q,np.ones(6),KP,Q)
            q=Q.copy();q[2]-=distance
            for _ in range(20):out=f.torque(Q,v,.02,q)
            values.append(out[2])
        slope=np.diff(values)/np.diff(-distances)
        self.assertLessEqual(float(max(abs(slope))),.25*KP[2]+1e-8)

    def test_stop_or_reversal_expires_credit_and_invalidate_keeps_fault(self):
        for ending in [ZERO,np.ones(6)*.1]:
            f=EquilibriumMotionFeedforward();f.capture(Q,np.ones(6),KP,Q)
            v=np.zeros(6);v[2]=-.1
            self.assertLess(f.torque(Q,v,.02,Q)[2],0.)
            np.testing.assert_array_equal(f.torque(Q,ending,.02,Q),ZERO)
            np.testing.assert_array_equal(f.torque(Q,v,.02,Q),ZERO)
        f.fault='test fault';f.invalidate();self.assertEqual(f.fault,'test fault')

    def test_preload_limit_and_bad_input_fault(self):
        f=EquilibriumMotionFeedforward();f.capture(Q,np.ones(6)*100,KP,Q);self.assertEqual(f.preload[2],1.74)
        f.capture(Q,np.ones(6),KP,Q);out=f.torque(np.full(6,np.nan),ZERO,.02,Q)
        self.assertIsNotNone(f.fault);np.testing.assert_array_equal(out,ZERO)
        f.reset();self.assertIsNone(f.fault);self.assertFalse(f.valid)

if __name__=='__main__':unittest.main(verbosity=2)
