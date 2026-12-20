"""ctypes wrapper for the standalone offline numerical model, with source pin."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
import tempfile

import numpy as np


class OfflineRollout:
    def __init__(self, *, friction_history=False, load_friction_history=False):
        source = (Path(__file__).with_name('probe_load_friction_history_kernel.cpp')
            if load_friction_history else Path(__file__).with_name('probe_friction_history_kernel.cpp')
            if friction_history else Path(__file__).with_suffix('.cpp'))
        self.source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        directory = Path(tempfile.mkdtemp(prefix='rebot_offline_numerics_'))
        library = directory/'rollout.so'
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(source),'-o',str(library)],check=True)
        self.library_sha256 = hashlib.sha256(library.read_bytes()).hexdigest()
        self.lib = ctypes.CDLL(str(library))
        self.fn = self.lib.probe_rollout
        self.fn.argtypes = [ctypes.c_int]+[ctypes.POINTER(ctypes.c_double)]*8+[
            ctypes.c_double,ctypes.c_double,ctypes.c_double,ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),ctypes.POINTER(ctypes.c_double)]
        self.fn.restype = ctypes.c_int

    def run(self, parameters, case, *, delay_s=0., substeps=24):
        values = [np.ascontiguousarray(case[key],dtype=np.float64)
            for key in ('t','command_q','command_v','kp','kd','ff')]
        n = len(values[0])
        if any(value.shape!=(n,) or not np.isfinite(value).all() for value in values):
            raise ValueError('Invalid frozen command arrays')
        geometry = np.array([*case['plant_parameters'][:3],case['q0'][2]],dtype=np.float64)
        parameters = np.ascontiguousarray(parameters,dtype=np.float64)
        if parameters.shape!=(7,) or not np.isfinite(parameters).all():
            raise ValueError('Invalid numerical parameters')
        q,v = np.empty(n),np.empty(n)
        pointer = lambda a:a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        # 6 command arrays + geometry + parameters = 8 input pointers.
        code = self.fn(n,*map(pointer,values),pointer(geometry),pointer(parameters),
            float(case['measured_q'][0]),float(case['measured_v'][0]),
            float(delay_s),int(substeps),pointer(q),pointer(v))
        if code:
            raise ValueError('Offline rollout failed: '+str(code))
        return q,v
