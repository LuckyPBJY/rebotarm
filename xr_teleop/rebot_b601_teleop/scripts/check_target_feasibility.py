#!/usr/bin/env python3
"""Independent LP verification of the offline velocity tracking lower bound."""
from pathlib import Path
import sys
import unittest
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tools'))
from audit_target_feasibility import velocity_tracking_bound


class Tests(unittest.TestCase):
    def test_two_point_reachable_and_unreachable_commands(self):
        self.assertAlmostEqual(velocity_tracking_bound([0.,.1],[0.,.4],.6)['minimum_uniform_error_rad'],.17)
        self.assertEqual(velocity_tracking_bound([0.,.1],[0.,.04],.6)['minimum_uniform_error_rad'],0.)
        self.assertAlmostEqual(velocity_tracking_bound([0.,.1],[.4,0.],.6)['minimum_uniform_error_rad'],.17)

    def test_exact_match_to_independent_minimax_linear_program(self):
        rng=np.random.default_rng(20261109)
        for _ in range(60):
            n=int(rng.integers(2,30));t=np.cumsum(rng.uniform(.01,.04,n));y=rng.normal(0,.2,n);v=float(rng.uniform(.2,1.))
            # Variables are every fitted sample and one uniform error. Only
            # neighboring fitted velocities are needed by triangle inequality.
            inequalities=[];rhs=[]
            for i in range(n):
                row=np.zeros(n+1);row[i]=1.;row[-1]=-1.;inequalities.extend([row,row.copy()]);inequalities[-1][i]=-1.
                rhs.extend([y[i],-y[i]])
            for i in range(n-1):
                row=np.zeros(n+1);row[i+1]=1.;row[i]=-1.
                inequalities.extend([row,-row]);rhs.extend([v*(t[i+1]-t[i])]*2)
            objective=np.zeros(n+1);objective[-1]=1.
            result=linprog(objective,A_ub=np.array(inequalities),b_ub=np.array(rhs),
                           bounds=[(None,None)]*n+[(0.,None)],method='highs')
            self.assertTrue(result.success)
            calculated=velocity_tracking_bound(t,y,v)
            self.assertAlmostEqual(result.fun,calculated['minimum_uniform_error_rad'],places=10)
            i,j=calculated['witness_indices']
            self.assertAlmostEqual(max(0.,abs(y[j]-y[i])-v*(t[j]-t[i]))/2,result.fun,places=10)

    def test_time_origin_and_position_sign_invariance(self):
        t=np.array([0.,.02,.07,.1]);q=np.array([0.,.13,-.02,.2])
        a=velocity_tracking_bound(t,q,.6);b=velocity_tracking_bound(t+1e6,-q+10.,.6)
        self.assertAlmostEqual(a['minimum_uniform_error_rad'],b['minimum_uniform_error_rad'],places=9)
        self.assertEqual(a['witness_indices'],b['witness_indices'])

    def test_rejects_invalid_data_and_does_not_modify_inputs(self):
        t=np.array([0.,.02,.06]);q=np.array([0.,.2,-.1]);a=t.copy();b=q.copy()
        velocity_tracking_bound(t,q,.6);np.testing.assert_array_equal(t,a);np.testing.assert_array_equal(q,b)
        for times,targets,v in (([0.,0.],[0.,1.],.6),([0.,.1],[0.,np.nan],.6),([],[],.6),([0.,.1],[0.],.6),([0.],[0.],0.)):
            with self.assertRaises(ValueError):velocity_tracking_bound(times,targets,v)


if __name__=='__main__':unittest.main(verbosity=2)
