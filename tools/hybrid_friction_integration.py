"""Offline hybrid stiction hypothesis, without drive imports or hardware I/O."""
import ctypes
import hashlib
from pathlib import Path
import subprocess

import numpy as np
from fit_timed_friction_model import POSITION_CODE,VELOCITY_CODE

PARAMETER_ORDER=['link_inertia_scale','load_bias_nm','positive_kinetic_nm','negative_kinetic_nm',
    'positive_static_excess_nm','negative_static_excess_nm','viscous_nm_s_rad','host_alignment_offset_s']


def solver(folder):
    source=Path(__file__).with_name('offline_hybrid_friction_solver.cpp')
    sha=hashlib.sha256(source.read_bytes()).hexdigest();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    binary=folder/(sha+'.so')
    if not binary.exists():subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(binary)],check=True)
    lib=ctypes.CDLL(str(binary.resolve()));ptr=ctypes.POINTER(ctypes.c_double)
    lib.hybrid_friction_rollout.argtypes=[ctypes.c_int,ptr,ctypes.c_int,ptr,ptr,ptr,ctypes.c_double,ptr]
    lib.hybrid_friction_rollout.restype=ctypes.c_int
    lib.hybrid_spatial_rollout.argtypes=[ctypes.c_int,ptr,ctypes.c_int,ptr,ptr,ptr,ptr,ctypes.c_double,ptr]
    lib.hybrid_spatial_rollout.restype=ctypes.c_int
    lib.hybrid_aging_rollout.argtypes=[ctypes.c_int,ptr,ctypes.c_int,ptr,ptr,ptr,ptr,ptr,ctypes.c_double,ptr]
    lib.hybrid_aging_rollout.restype=ctypes.c_int
    return lib,sha


def integrate(lib,epochs,command_t,commands,constants,step=.0005,spatial=None,aging=None):
    def arr(a):return np.ascontiguousarray(a,dtype=np.float64)
    t,ct,u,c=map(arr,(epochs,command_t,commands,constants));out=np.empty((len(t),3 if aging is not None else 2))
    ptr=ctypes.POINTER(ctypes.c_double)
    def p(a):return a.ctypes.data_as(ptr)
    if aging is not None:
        aging=arr(aging)
        if aging.shape!=(4,):raise ValueError('Positive/negative aging excess, recovery time and initial strength required')
        if spatial is not None:
            spatial=arr(spatial)
            if spatial.shape!=(6,):raise ValueError('Two spatial potential triplets required')
        result=lib.hybrid_aging_rollout(len(t),p(t),len(ct),p(ct),p(u),p(c),p(spatial) if spatial is not None else None,p(aging),step,p(out))
    elif spatial is None:
        result=lib.hybrid_friction_rollout(len(t),p(t),len(ct),p(ct),p(u),p(c),step,p(out))
    else:
        spatial=arr(spatial)
        if spatial.shape!=(6,):raise ValueError('Two frequency/cosine/sine triplets required')
        result=lib.hybrid_spatial_rollout(len(t),p(t),len(ct),p(ct),p(u),p(c),p(spatial),step,p(out))
    if result:raise ValueError('Hybrid numerical failure: '+str(result))
    return out


def trajectory(lib,capture,parameters,rotor,step=.0005,spatial=None):
    scale,bias,fp,fn,ep,en,viscous,delay=parameters
    q0=capture['q'][0,2]+POSITION_CODE/2;v0=capture['v'][0,2]+VELOCITY_CODE/2
    if abs(v0)<2e-6:v0=0.
    constants=[capture['mass'][0,2,2]*scale+rotor,q0,v0,capture['q'][0,2],
        *capture['gravity_coefficients'],bias,fp,fn,fp+ep,fn+en,viscous]
    return integrate(lib,capture['t'],capture['command_t']+delay,capture['command'],constants,step,spatial)


AGING_PARAMETER_ORDER=['link_inertia_scale','effective_load_bias_nm','kinetic_nm',
    'positive_immediate_static_excess_nm','negative_immediate_static_excess_nm',
    'viscous_nm_s_rad','host_alignment_offset_s','positive_aging_excess_nm',
    'negative_aging_excess_nm','static_recovery_s']


def aging_trajectory(lib,capture,parameters,rotor,step=.0005,spatial=None):
    scale,bias,fc,ep,en,viscous,delay,ap,an,recovery=parameters
    q0=capture['q'][0,2]+POSITION_CODE/2;v0=capture['v'][0,2]+VELOCITY_CODE/2
    if abs(v0)<2e-6:v0=0.
    constants=[capture['mass'][0,2,2]*scale+rotor,q0,v0,capture['q'][0,2],
        *capture['gravity_coefficients'],bias,fc,fc,fc+ep,fc+en,viscous]
    return integrate(lib,capture['t'],capture['command_t']+delay,capture['command'],constants,
        step,spatial,aging=[ap,an,recovery,1.])
