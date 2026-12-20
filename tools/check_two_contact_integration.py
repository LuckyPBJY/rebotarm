#!/usr/bin/env python3
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from scipy.linalg import expm
from two_contact_integration import solver,integrate


def constants(**changes):
    names='Jm Jl K C qm vm ql vl go gc gs gb fmk fms flk fls bm bl'.split()
    values=[.04,.28,1000,.1,0,0,0,0,0,0,0,0,.2,1,.2,1,0,0]
    for key,value in changes.items():values[names.index(key)]=value
    return values


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.tmp=TemporaryDirectory();cls.lib,_=solver(cls.tmp.name)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def test_preloaded_two_static_contacts_remain_at_distinct_positions(self):
        c=constants(ql=.0005,fms=2,fls=2);t=np.linspace(0,1,101)
        out=integrate(self.lib,t,[0],[[0,0,0,0,0]],c)
        np.testing.assert_array_equal(out,np.tile([0,0,.0005,0],(len(t),1)))
    def test_uncoupled_stops_have_exact_displacements(self):
        c=constants(Jm=1,Jl=2,K=0,C=0,vm=.3,vl=.2,fmk=1,fms=2,flk=.5,fls=1)
        out=integrate(self.lib,np.linspace(0,2,201),[0],[[0,0,0,0,0]],c)
        np.testing.assert_allclose(out[-1],[.045,0,.08,0],atol=1e-10)
    def test_sliding_modes_match_independent_matrix_exponential(self):
        c=constants(vm=1,vl=1,fmk=.2,fms=.3,flk=.2,fls=.3);t=np.linspace(0,.02,101)
        u=[.1,0,33,5,8];out=integrate(self.lib,t,[0],[u],c,.0001)
        jm,jl,k,d=c[:4];a=np.array([[0,1,0,0],[-(33+k)/jm,-(5+d)/jm,k/jm,d/jm],
            [0,0,0,1],[k/jl,d/jl,-k/jl,-d/jl]])
        b=np.array([0,(33*.1+8-.2)/jm,0,-.2/jl]);aug=np.zeros((5,5));aug[:4,:4]=a;aug[:4,4]=b
        ref=np.array([(expm(aug*s)@np.array([0,1,0,1,1]))[:4] for s in t])
        self.assertTrue(np.all(out[:,[1,3]]>0));np.testing.assert_allclose(out,ref,atol=2e-9,rtol=1e-8)
    def test_locked_load_releases_at_analytic_elastic_threshold(self):
        release=np.arcsin(.05*np.sqrt(10))/np.sqrt(10)
        t=np.array([0,release-1e-5,release+1e-5,.2]);c=constants(Jm=1,Jl=1,K=10,C=0,vm=1,fmk=0,fms=0,flk=.2,fls=.5)
        out=integrate(self.lib,t,[0],[[0,0,0,0,0]],c,.001)
        self.assertEqual(out[1,3],0);self.assertGreater(out[2,3],0)
    def test_frictionless_two_inertia_system_conserves_energy(self):
        c=constants(qm=.01,C=0,fmk=0,fms=0,flk=0,fls=0);t=np.linspace(0,1,1001)
        out=integrate(self.lib,t,[0],[[0,0,0,0,0]],c,.0001)
        energy=.5*c[0]*out[:,1]**2+.5*c[1]*out[:,3]**2+.5*c[2]*(out[:,0]-out[:,2])**2
        self.assertLess(np.ptp(energy),1e-8)
    def test_same_motor_pose_different_preload_has_different_breakaway(self):
        t=np.linspace(0,1,1001);ct=np.arange(0,1.001,.01);u=np.c_[np.zeros((len(ct),4)),2*ct]
        a=integrate(self.lib,t,ct,u,constants(K=1000,C=0,ql=.0005,fms=1,fls=2),.0002)
        b=integrate(self.lib,t,ct,u,constants(K=1000,C=0,ql=-.0005,fms=1,fls=2),.0002)
        first=lambda states:t[np.flatnonzero(abs(states[:,1])>1e-5)[0]]
        self.assertGreater(first(b)-first(a),.4)


if __name__=='__main__':unittest.main(verbosity=2)
