"""Fast offline adaptive integration; qualify against independent Radau."""
import ctypes as ct
import hashlib
from pathlib import Path
import subprocess

import numpy as np

from fit_bristle_friction_model import decode
from fit_timed_friction_model import POSITION_CODE, VELOCITY_CODE


def adaptive_solver(directory):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).with_name('offline_adaptive_friction_solver.cpp')
    digest = hashlib.sha256(source.read_bytes()).hexdigest(); path = directory / ('adaptive_' + digest[:12] + '.so')
    if not path.exists():
        subprocess.run(['g++', '-std=c++17', '-O3', '-shared', '-fPIC', str(source), '-o', str(path)], check=True)
    lib = ct.CDLL(str(path.resolve()))
    array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags='C_CONTIGUOUS')
    integers = np.ctypeslib.ndpointer(dtype=np.uint64, ndim=1, flags='C_CONTIGUOUS')
    lib.adaptive_friction_rollout.argtypes = [ct.c_int, ct.c_size_t, array, ct.c_size_t,
        array, array, array, ct.c_double, array, integers]
    lib.adaptive_friction_rollout.restype = ct.c_int
    return lib, digest


def adaptive_trajectory(lib, capture, parameters, *, rtol=1e-10, include_load=False, statistics=False):
    scale, bias, fc, excess, width, stiffness, viscous = decode(parameters[:7])
    elastic = len(parameters) == 11
    fraction, spring, damper = (parameters[8], np.exp(parameters[9]), np.exp(parameters[10])) if elastic else (.1, 1000., .2)
    constants = np.array([capture['mass'][0, 2, 2] * scale,
        capture['q'][0, 2] + POSITION_CODE / 2., capture['v'][0, 2] + VELOCITY_CODE / 2.,
        capture['q'][0, 2], *capture['gravity_coefficients'], bias, fc, excess, width, stiffness, viscous,
        capture['tau'][0, 2], capture['nonlinear'][0, 2], fraction, spring, damper], dtype=np.float64)
    states = np.empty((len(capture['t']), 5 if elastic else 3)); counts = np.zeros(4, dtype=np.uint64)
    code = lib.adaptive_friction_rollout(int(elastic), len(states), np.ascontiguousarray(capture['t']),
        len(capture['command_t']), np.ascontiguousarray(capture['command_t'] + parameters[7]),
        np.ascontiguousarray(capture['command'].reshape(-1)), constants, rtol, states.reshape(-1), counts)
    if code != 0:
        raise ValueError(f'Adaptive model integration failed (numerical code{code})')
    if statistics:
        return states, dict(accepted_steps=int(counts[0]), rejected_steps=int(counts[1]), rhs_evaluations=int(counts[2]))
    result = (states[:, 0], states[:, 1], states[:, 2]) if elastic and include_load else (states[:, 0], states[:, 1])
    return result
