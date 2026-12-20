#!/usr/bin/env python3
"""Independent KKT, analytic and enumeration tests. No devices constructed."""
from pathlib import Path
import itertools,sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from rebot_b601_teleop.offline_dynamics import solve_implicit_friction,friction_kkt_residual


def enumerate_solution(A,b,f):
    for signs in itertools.product((-1.,0.,1.),repeat=len(b)):
        sign=np.array(signs);active=np.flatnonzero(sign);v=np.zeros(len(b))
        if len(active):v[active]=np.linalg.solve(A[np.ix_(active,active)],b[active]-f[active]*sign[active])
        if np.any(v[active]*sign[active]<=0):continue
        if friction_kkt_residual(A,b,f,v)<1e-9:return v
    raise AssertionError('No enumerated convex optimum')


class Tests(unittest.TestCase):
    def test_scalar_matches_exact_soft_threshold(self):
        for force in (-4.,-1.,-.2,0.,.2,1.,4.):
            s=solve_implicit_friction([[2.]],[force],[.5],[3.])
            np.testing.assert_allclose(s.velocity,[np.sign(force)*max(abs(force)-.5,0)/2],atol=1e-12)

    def test_no_friction_reproduces_linear_implicit_system(self):
        A=np.array([[2.,.7],[.7,1.]]);b=np.array([.2,-.5])
        s=solve_implicit_friction(A,b,np.zeros(2),np.zeros(2))
        np.testing.assert_allclose(s.velocity,np.linalg.solve(A,b),atol=1e-11)

    def test_coupled_solutions_match_exhaustive_sign_enumeration(self):
        rng=np.random.default_rng(173736)
        for _ in range(60):
            raw=rng.normal(size=(3,3));A=raw@raw.T+.002*np.eye(3)
            b=rng.normal(size=3);f=rng.uniform(.01,.8,3)
            s=solve_implicit_friction(A,b,f,rng.normal(size=3))
            np.testing.assert_allclose(s.velocity,enumerate_solution(A,b,f),rtol=1e-9,atol=1e-9)

    def test_strong_coupling_does_not_accept_the_old_unconverged_eight_sweeps(self):
        A=np.array([[1.,.999],[.999,1.]]);b=np.array([.2,-.1]);f=np.array([.02,.03]);v=np.zeros(2)
        for _ in range(8):
            for j in range(2):
                r=b[j]-A[j]@v+A[j,j]*v[j];v[j]=np.sign(r)*max(abs(r)-f[j],0)/A[j,j]
        self.assertGreater(friction_kkt_residual(A,b,f,v),.1)
        result=solve_implicit_friction(A,b,f,np.zeros(2))
        self.assertLess(result.impulse_residual,1e-10);self.assertTrue(result.polished)
        np.testing.assert_allclose(result.velocity,enumerate_solution(A,b,f),rtol=1e-10,atol=1e-10)

    def test_result_is_independent_of_warm_start(self):
        rng=np.random.default_rng(811)
        for _ in range(30):
            raw=rng.normal(size=(6,6));A=raw@raw.T+1e-3*np.eye(6);b=rng.normal(size=6);f=rng.uniform(.01,.5,6)
            zero=solve_implicit_friction(A,b,f,np.zeros(6))
            random=solve_implicit_friction(A,b,f,rng.normal(size=6)*20)
            np.testing.assert_allclose(zero.velocity,random.velocity,rtol=1e-8,atol=1e-8)
            self.assertLess(friction_kkt_residual(A,b,f,random.velocity),1e-9)

    def test_unforced_implicit_damping_and_friction_dissipate_energy(self):
        M=np.array([[1.,.3],[.3,.2]]);D=np.diag([.2,.05]);h=.002;v=np.array([.4,-.2])
        energy=.5*v@M@v
        for _ in range(100):
            step=solve_implicit_friction(M+h*D,M@v,h*np.array([.1,.05]),v);v=step.velocity
            current=.5*v@M@v;self.assertLessEqual(current,energy+1e-12);energy=current

    def test_invalid_system_and_unconverged_limit_are_explicit_errors(self):
        for A in ([[1.,2.],[2.,1.]],[[1.,1.],[0.,1.]]):
            with self.assertRaises(ValueError):solve_implicit_friction(A,[0.,0.],[.1,.1],[0.,0.])
        with self.assertRaises(ValueError):solve_implicit_friction([[1.]],[1.],[-1.],[0.])
        A=np.array([[2.0367090257,-.1592086669,-1.7321045137],
                    [-.1592086669,1.7012504977,-.0355482160],
                    [-1.7321045137,-.0355482160,2.3350190495]])
        b=np.array([.3432270521,-.2100101516,-2.2849142166]);f=np.array([.4224929847,.8758315326,.4139339991])
        with self.assertRaisesRegex(RuntimeError,'did not converge'):
            solve_implicit_friction(A,b,f,np.zeros(3),max_sweeps=1)
        self.assertLess(solve_implicit_friction(A,b,f,np.zeros(3)).impulse_residual,1e-10)


if __name__=='__main__':unittest.main(verbosity=2)
