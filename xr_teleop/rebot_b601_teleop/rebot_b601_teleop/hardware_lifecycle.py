"""Worker ownership for the real-arm controller; no device imports."""
import threading
import time
from .diagnostic_io import safe_print as print


def run_owned_workers(owner, *, join_timeout=50.):
    owner._start_time=time.time();owner._stop_event=threading.Event()
    targets=[('_ik_thread',owner._ik_thread),('_control_thread',owner._control_thread)]
    if owner.enable_log_data:targets.append(('_data_logging_thread',owner._data_logging_thread))
    # CameraProcess captures independently and the control loop owns its ring.
    # The inherited idle preview thread adds a second shutdown owner for no
    # capture benefit. Thread-mode preview retains its existing worker.
    if owner.enable_camera and owner.camera_interface and owner.camera_mode!='process':
        targets.append(('_camera_thread',owner._camera_thread))
    owner._owned_worker_threads=[]
    try:
        for name,target in targets:
            worker=threading.Thread(name=name,target=target,args=(owner._stop_event,),daemon=True)
            worker.start();owner._owned_worker_threads.append(worker)
        print('Teleoperation running. Press Ctrl+C to exit.',flush=True)
        while not owner._stop_event.wait(.1):
            if not all(t.is_alive() for t in owner._owned_worker_threads):
                print('A worker has stopped. Shutting down.',flush=True);break
    except KeyboardInterrupt:
        print('Keyboard interrupt received.',flush=True)
    finally:
        owner._stop_event.set()
        deadline=time.monotonic()+join_timeout
        for worker in owner._owned_worker_threads:
            worker.join(max(0.,deadline-time.monotonic()))
        alive=[t.name for t in owner._owned_worker_threads if t.is_alive()]
        if alive:raise RuntimeError('Workers did not stop; XR client must remain owned: '+', '.join(alive))
        print('All owned workers have stopped.',flush=True)


def close_xr_after_workers(owner):
    alive=[t.name for t in getattr(owner,'_owned_worker_threads',[]) if t.is_alive()]
    if alive:raise RuntimeError('Refusing XR close while workers still use it: '+', '.join(alive))
    close=getattr(getattr(owner,'xr_client',None),'close',None)
    if close is not None and not getattr(owner,'_xr_closed',False):
        close();owner._xr_closed=True
        print('[XR] Client closed after worker shutdown.',flush=True)
