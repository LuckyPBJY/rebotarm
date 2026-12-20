#!/usr/bin/env python3
"""Regression cases where physical and observable event thresholds differ."""
import unittest
import numpy as np
from audit_native_actuator_response import wire_value
from breakaway_event_metrics import constraint_loss
from forward_fit_bristle_model import first_speed_event


def capture(physical_velocity):
    n=len(physical_velocity);t=np.linspace(0,1,n);physical_q=np.zeros(n)
    q=np.zeros((n,6));v=np.zeros((n,6))
    q[:,2]=wire_value(physical_q,-12.5,12.5,16)
    v[:,2]=wire_value(physical_velocity,-10,10,12)
    return dict(t=t,q=q,v=v),physical_q


class Checks(unittest.TestCase):
    def test_positive_unobservable_early_crossing_is_not_penalized(self):
        v=np.zeros(101);v[20]=.201;v[80]=.227
        c,q=capture(v)
        self.assertLess(c['v'][20,2],.2)
        self.assertAlmostEqual(first_speed_event(c['t'],c['v'][:,2])['time_s'],.8)
        self.assertEqual(constraint_loss(c,q,v,[]),0)
    def test_negative_observable_crossing_does_not_require_physical_point2(self):
        v=np.zeros(101);v[50]=-.199;c,q=capture(v)
        self.assertGreater(abs(c['v'][50,2]),.2)
        self.assertLess(abs(v[50]),.2)
        self.assertEqual(constraint_loss(c,q,v,[]),0)
    def test_genuine_observable_early_crossing_remains_penalized(self):
        actual=np.zeros(101);actual[80]=.227;c,q=capture(actual)
        model=actual.copy();model[20]=.21
        self.assertGreater(constraint_loss(c,q,model,[]),0)
    def test_missing_real_observable_crossing_remains_penalized(self):
        actual=np.zeros(101);actual[50]=-.21;c,q=capture(actual)
        self.assertGreater(constraint_loss(c,q,np.zeros(101),[]),0)


if __name__=='__main__':unittest.main(verbosity=2)
