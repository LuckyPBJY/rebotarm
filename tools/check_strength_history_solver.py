#!/usr/bin/env python3
"""Analytic static/recovery/slip checks of an offline friction hypothesis."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from check_timed_friction_rollout import fixture
from fit_timed_friction_model import VELOCITY_CODE
from fit_strength_history_model import solver, trajectory, initial_strength


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory=TemporaryDirectory();cls.lib,_=solver(Path(cls.directory.name))
        cls.history=dict(ns=np.array([0,100000000],np.int64),q=np.array([0.,0.]))

    @classmethod
    def tearDownClass(cls):cls.directory.cleanup()

    def test_static_strength_recovers_at_rest_analytically(self):
        c=fixture();c['command']=np.array([[0.,0.,0.,0.,0.]])
        p=[1.,0.,.5,1.,1.,0.,1.,.01,0.]
        states,s0,width=trajectory(self.lib,c,self.history,p,0.)
        np.testing.assert_allclose(states[:,2],1-(1-s0)*np.exp(-c['t']),atol=1e-10)
        np.testing.assert_array_equal(states[:,:2],0.)
        self.assertAlmostEqual(width,np.exp(-.1))

    def test_kinetic_force_matches_constant_acceleration_both_signs(self):
        for drive in (-2.,2.):
            c=fixture();c['command']=np.array([[0.,0.,0.,0.,drive]])
            p=[1.,0.,.5,0.,0.,0.,1.,.01,0.]
            states,_,_=trajectory(self.lib,c,self.history,p,0.,step=.0001)
            acceleration=np.sign(drive)*1.5/.2
            np.testing.assert_allclose(states[:,1],acceleration*c['t'],atol=1e-9)
            np.testing.assert_allclose(states[:,0],.5*acceleration*c['t']**2,atol=.000376)

    def test_strength_slip_and_recovery_match_constant_speed_solution(self):
        c=fixture();c['v'][:,2]=.2-VELOCITY_CODE/2;c['command']=np.array([[0.,0.,0.,0.,.5]])
        p=[1.,0.,.5,0.,0.,0.,1.,.01,0.]
        states,s0,_=trajectory(self.lib,c,self.history,p,0.)
        equilibrium=1/21.;expected=equilibrium+(s0-equilibrium)*np.exp(-21*c['t'])
        np.testing.assert_allclose(states[:,2],expected,atol=1e-10)
        np.testing.assert_allclose(states[:,1],.2,atol=1e-10)


if __name__=='__main__':unittest.main(verbosity=2)
