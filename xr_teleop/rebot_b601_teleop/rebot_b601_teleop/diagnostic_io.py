"""Real-process diagnostics may fail; motor ownership must not depend on them.

Failed console writes are retained in a bounded memory ring without attempting
another disk write. Disk capacity checks run before enabling or in the writer
process, never in the motor control loop.
"""
import builtins
from collections import deque
import errno
from pathlib import Path
import shutil
import sys
import time

_failures=deque(maxlen=32)
_failure_count=0


def remember_io_failure(kind,error):
    global _failure_count
    _failure_count+=1
    _failures.append(dict(t_mono_ns=time.monotonic_ns(),kind=kind,error=str(error)[:400]))


def diagnostic_io_status():
    return dict(failure_count=_failure_count,recent_failures=list(_failures))


def safe_print(*args,**kwargs):
    try:return builtins.print(*args,**kwargs)
    except (OSError,ValueError) as error:
        remember_io_failure('console',error)


class ResilientTextStream:
    def __init__(self,stream):self.stream=stream

    def write(self,value):
        try:return self.stream.write(value)
        except (OSError,ValueError) as error:
            remember_io_failure('console_write',error);return len(value)

    def flush(self):
        try:return self.stream.flush()
        except (OSError,ValueError) as error:remember_io_failure('console_flush',error)

    def __getattr__(self,name):return getattr(self.stream,name)


def protect_standard_streams():
    # Called only by the real controller/writer. Simulation streams are not
    # changed, and repeated initialization does not stack wrappers.
    for name in ('stdout','stderr'):
        stream=getattr(sys,name)
        if stream is not None and not isinstance(stream,ResilientTextStream):
            setattr(sys,name,ResilientTextStream(stream))


def recording_disk_free(path):
    path=Path(path).expanduser().resolve()
    while not path.exists():
        if path.parent==path:raise FileNotFoundError(path)
        path=path.parent
    return shutil.disk_usage(path).free


def require_recording_capacity(path,minimum_free_bytes=2*1024**3):
    free=recording_disk_free(path)
    if free<minimum_free_bytes:
        raise OSError(errno.ENOSPC,f'Recording capacity insufficient: free={free} required={minimum_free_bytes}; motors must remain disabled')
    return free


class WriterDiskReserve:
    def __init__(self,path,reserve_bytes=512*1024**2,interval_s=1.,*,probe=recording_disk_free,clock=time.monotonic):
        if reserve_bytes<0 or interval_s<=0:raise ValueError('Invalid disk reserve policy')
        self.path=path;self.reserve_bytes=int(reserve_bytes);self.interval_s=float(interval_s)
        self.probe=probe;self.clock=clock;self.next_check=0.

    def check(self,next_bytes=0,*,force=False):
        now=self.clock()
        if not force and now<self.next_check:return
        free=self.probe(self.path);self.next_check=now+self.interval_s
        required=self.reserve_bytes+max(0,int(next_bytes))
        if free<required:
            raise OSError(errno.ENOSPC,f'Recording disk reserve reached before exhaustion: free={free}, reserve+payload={required}; keep .tmp and stop recording only')
