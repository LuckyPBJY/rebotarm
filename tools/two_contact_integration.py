"""Standalone offline stick-slip integrator; no motor or robot dependencies."""
import ctypes
import hashlib
from pathlib import Path
import subprocess

import numpy as np


def solver(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_name('offline_two_contact_solver.cpp');sha=hashlib.sha256(source.read_bytes()).hexdigest()
    binary=folder/(sha+'.so')
    if not binary.exists():subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(binary)],check=True)
    lib=ctypes.CDLL(str(binary.resolve()));ptr=ctypes.POINTER(ctypes.c_double)
    lib.two_contact_rollout.argtypes=[ctypes.c_int,ptr,ctypes.c_int,ptr,ptr,ptr,ctypes.c_double,ptr]
    lib.two_contact_rollout.restype=ctypes.c_int
    return lib,sha


def integrate(lib,epochs,command_epochs,commands,constants,step=.0002):
    t,ct,u,c=[np.ascontiguousarray(x,dtype=np.float64) for x in (epochs,command_epochs,commands,constants)]
    if (t.ndim!=1 or not len(t) or t[0]!=0 or np.any(np.diff(t)<=0) or ct.ndim!=1 or not len(ct)
            or np.any(np.diff(ct)<=0) or ct[0]>0 or u.shape!=(len(ct),5) or c.shape!=(18,)
            or not all(np.isfinite(x).all() for x in (t,ct,u,c)) or not np.isfinite(step) or step<=0):
        raise ValueError('Finite ordered epochs, five command scalars and18 constants required')
    if (min(c[:2])<=0 or min(c[2:4])<0 or min(c[12:])<0 or c[13]<c[12] or c[15]<c[14]):
        raise ValueError('Positive inertias and passive stiffness/damping/friction required')
    out=np.empty((len(t),4));ptr=ctypes.POINTER(ctypes.c_double)
    def p(a):return a.ctypes.data_as(ptr)
    result=lib.two_contact_rollout(len(t),p(t),len(ct),p(ct),p(u),p(c),float(step),p(out))
    if result:raise ValueError('Two-contact numerical failure: '+str(result))
    return out
