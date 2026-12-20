#!/usr/bin/env python3
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scipy.integrate import solve_ivp
from hybrid_friction_integration import solver,integrate


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=TemporaryDirectory();cls.lib,_=solver(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_static_force_is_set_valued_and_no_creep(self):
        t=np.linspace(0,1,101);c=[.3,0,0,0,0,0,0,.8,.9,2,2.5,.2]
        out=integrate(self.lib,t,[0],[[0,0,0,0,1.8]],c)
        np.testing.assert_array_equal(out,np.zeros_like(out))
    def test_static_to_kinetic_drop_matches_independent_radau(self):
        t=np.linspace(0,.2,101);c=[.3,0,0,0,0,0,0,1,1,2,2,.2];u=[.1,0,33,5,0]
        out=integrate(self.lib,t,[0],[u],c)
        def rhs(t,y):return [y[1],(33*(.1-y[0])-5.2*y[1]-1)/.3]
        ref=solve_ivp(rhs,[0,t[-1]],[0,0],method='Radau',t_eval=t,rtol=1e-11,atol=1e-13)
        self.assertTrue(np.all(out[1:,1]>0));np.testing.assert_allclose(out,ref.y.T,atol=2e-10,rtol=1e-8)
    def test_stop_is_located_and_restick_remains_stopped(self):
        t=np.linspace(0,2,201);c=[1,0,.3,0,0,0,0,1,1,2,2,0]
        out=integrate(self.lib,t,[0],[[0,0,0,0,0]],c,.001)
        self.assertAlmostEqual(out[-1,0],.045,places=10);self.assertEqual(out[-1,1],0.)
    def test_reversal_releases_in_opposite_direction(self):
        t=np.linspace(0,1,101);c=[.3,0,0,0,0,0,0,1,1,2,2,.2]
        out=integrate(self.lib,t,[0,.5],[[0,0,0,5,3],[0,0,0,5,-3]],c)
        self.assertGreater(out[49,1],0);self.assertLess(out[-1,1],0)
    def test_step_refinement_for_repeated_stick_slip(self):
        t=np.linspace(0,10,501);ct=np.arange(0,10.001,.02)
        u=np.c_[.02*ct,np.full(len(ct),.02),np.full(len(ct),33),np.full(len(ct),5),np.zeros(len(ct))]
        c=[.3,0,0,0,0,0,0,1,1,2.5,2.5,.2]
        a=integrate(self.lib,t,ct,u,c,.001);b=integrate(self.lib,t,ct,u,c,.0005)
        np.testing.assert_allclose(a,b,atol=1e-7,rtol=1e-6)
        self.assertGreater(max(a[:,1]),.15)
    def test_zero_spatial_coefficients_preserve_original_solution(self):
        t=np.linspace(0,.3,101);c=[.3,0,0,0,0,0,0,1,1,2,2,.2];u=[[.1,0,33,5,0]]
        a=integrate(self.lib,t,[0],u,c)
        b=integrate(self.lib,t,[0],u,c,spatial=[40,0,0,560,0,0])
        np.testing.assert_array_equal(a,b)
    def test_spatial_potential_is_conservative_without_drive_or_friction(self):
        t=np.linspace(0,1,101);c=[1,0,1,0,0,0,0,0,0,0,0,0]
        out=integrate(self.lib,t,[0],[[0,0,0,0,0]],c,spatial=[40,.1,.2,560,0,0])
        energy=.5*out[:,1]**2+.1/40*np.sin(40*out[:,0])-.2/40*np.cos(40*out[:,0])
        self.assertLess(np.ptp(energy),1e-9)
    def test_rest_recovers_static_capacity_without_injecting_motion(self):
        t=np.linspace(0,1,101);c=[.3,0,0,0,0,0,0,1,1,2,2,.2]
        out=integrate(self.lib,t,[0,.5],[[0,0,0,0,0],[0,0,0,0,2.5]],c,aging=[2,2,.2,0])
        np.testing.assert_array_equal(out[:,:2],np.zeros((len(t),2)))
        self.assertAlmostEqual(out[-1,2],1-np.exp(-5),places=12)
        weak=integrate(self.lib,t,[0],[[0,0,0,0,2.5]],c,aging=[2,2,.2,0])
        self.assertGreater(weak[10,1],0);self.assertEqual(weak[10,2],0)
    def test_zero_aging_amplitude_keeps_original_trajectory(self):
        t=np.linspace(0,.3,101);c=[.3,0,0,0,0,0,0,1,1,2,2,.2];u=[[.1,0,33,5,0]]
        a=integrate(self.lib,t,[0],u,c)
        b=integrate(self.lib,t,[0],u,c,aging=[0,0,1,1])
        np.testing.assert_array_equal(a,b[:,:2])


if __name__=='__main__':unittest.main(verbosity=2)
