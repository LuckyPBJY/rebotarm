"""Converged implicit dry-friction solves for offline conditional plants only.

Solve min_v .5*v.T*A*v - rhs.T*v + sum(dry_impulse*abs(v)).
A is the SPD mass plus implicit damping matrix. Acceptance requires the full
KKT residual; a fixed number of coordinate sweeps is never accepted blindly.
No hardware entry imports or selects this numerical plant.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class FrictionStep:
    velocity: np.ndarray
    impulse_residual: float
    sweeps: int
    polished: bool


def friction_kkt_residual(matrix,rhs,dry_impulse,velocity):
    gradient=matrix@velocity-rhs
    return float(np.max(np.where(velocity!=0.,abs(gradient+dry_impulse*np.sign(velocity)),
                                  np.maximum(abs(gradient)-dry_impulse,0.))))


def solve_implicit_friction(matrix,rhs,dry_impulse,initial_velocity,*,atol=1e-11,max_sweeps=256):
    A=np.asarray(matrix,float);b=np.asarray(rhs,float);f=np.asarray(dry_impulse,float)
    v=np.asarray(initial_velocity,float).copy();n=len(b)
    if (A.shape!=(n,n) or f.shape!=(n,) or v.shape!=(n,) or n==0
            or not np.isfinite(np.r_[A.ravel(),b,f,v,atol]).all() or np.any(f<0)
            or atol<=0 or max_sweeps<1 or not np.allclose(A,A.T,rtol=1e-12,atol=1e-14)):
        raise ValueError('Invalid implicit dry-friction system')
    try:np.linalg.cholesky(A)
    except np.linalg.LinAlgError as error:raise ValueError('Implicit mass/damping matrix must be positive definite') from error
    tolerance=atol*max(1.,float(np.max(abs(b))));polished=False
    for sweep in range(1,max_sweeps+1):
        for j in range(n):
            residual=b[j]-A[j]@v+A[j,j]*v[j]
            v[j]=np.sign(residual)*max(abs(residual)-f[j],0.)/A[j,j]
        residual=friction_kkt_residual(A,b,f,v)
        if residual<=tolerance:return FrictionStep(v,residual,sweep,polished)
        # Polish the current nonzero orthant exactly. If its minimizer crosses
        # an orthant boundary, stop at the first zero; the following coordinate
        # sweep may activate the correct new sign. Both steps decrease the
        # strictly convex objective, rather than freezing a wrong friction sign.
        active=np.flatnonzero(v!=0.)
        proposal=np.zeros(n)
        if len(active):
            proposal[active]=np.linalg.solve(A[np.ix_(active,active)],b[active]-f[active]*np.sign(v[active]))
        crossing=active[(proposal[active]*v[active])<=0.]
        fraction=1.
        if len(crossing):
            fraction=min(1.,float(np.min(-v[crossing]/(proposal[crossing]-v[crossing]))))
        v+=fraction*(proposal-v);v[abs(v)<1e-14]=0.;polished=True
        residual=friction_kkt_residual(A,b,f,v)
        if residual<=tolerance:return FrictionStep(v,residual,sweep,polished)
    raise RuntimeError(f'Implicit dry-friction solve did not converge: residual={residual:.9g}, tolerance={tolerance:.9g}')
