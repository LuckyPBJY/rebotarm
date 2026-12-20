"""Own JPEG decoding and websocket serialization in a device-free subprocess.

Only compressed observations and small action arrays cross the parent pipe.
The worker never receives a device/controller object or an inherited serial FD:
spawn, rather than fork, is mandatory.
"""
import multiprocessing as mp
import threading
import gc
from multiprocessing.connection import wait as wait_handles


def _worker(pipe, factory):
    transport = None
    try:
        from .bridge import ObservationStore, configure_image_runtime
        import numpy as np
        configure_image_runtime()
        core = getattr(np, '_core', None)
        (core if core is not None else np.core).multiarray._set_madvise_hugepage(False)
        transport = factory()
        gc.collect()
        gc.freeze()  # Imported static graphs need not be rescanned per request.
        pipe.send(('ready', transport.metadata,
                   dict(static_heap_frozen=True, automatic_gc_enabled=gc.isenabled(),
                        frozen_objects=gc.get_freeze_count())))
        while True:
            message = pipe.recv()
            if message is None:
                break
            sequence, observation = message
            encoded = observation.get('_encoded_observation')
            if encoded is not None:
                materialized = encoded.decode(ObservationStore.decode_rgb)
                if 'rtc' in observation:
                    materialized['rtc'] = observation['rtc']
                observation = materialized
            pipe.send(('result', sequence, transport.infer(observation)))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as error:
        try:
            pipe.send(('error', type(error).__name__+': '+str(error)))
        except (OSError, EOFError):
            pass
    finally:
        if transport is not None:
            try:
                transport.abort()
            except Exception:
                pass
        pipe.close()


class ProcessTransport:
    accepts_encoded_observations = True

    def __init__(self, factory, *, startup_timeout=15., response_timeout=3.):
        if startup_timeout <= 0 or response_timeout <= 0:
            raise ValueError('Positive worker timeouts required')
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = threading.Event()
        self._sequence = 0
        self._response_timeout = response_timeout
        context = mp.get_context('spawn')
        self._pipe, child = context.Pipe()
        self._process = context.Process(target=_worker, args=(child, factory),
                                        name='policy-image-rpc', daemon=True)
        try:
            self._process.start()
            child.close()
            if not self._pipe.poll(startup_timeout):
                raise TimeoutError('Isolated policy worker startup timed out')
            reply = self._pipe.recv()
            if reply[0] != 'ready':
                raise RuntimeError('Isolated policy worker startup failed: '+str(reply))
            self.metadata = reply[1]
            self._worker_runtime = reply[2]
        except BaseException:
            child.close()
            self.abort()
            raise

    def infer(self, observation):
        with self._lock:
            if self._closed.is_set():
                raise RuntimeError('Isolated policy worker is closed')
            self._sequence += 1
            sequence = self._sequence
            try:
                self._pipe.send((sequence, observation))
                if not self._pipe.poll(self._response_timeout):
                    raise TimeoutError('Isolated policy worker response timed out')
                reply = self._pipe.recv()
                if reply[0] == 'error':
                    raise RuntimeError('Isolated policy worker: '+reply[1])
                if reply[0] != 'result' or reply[1] != sequence:
                    raise RuntimeError('Isolated policy worker response sequence mismatch')
                return reply[2]
            except TimeoutError:
                self.abort()
                raise
            except (OSError, EOFError) as error:
                raise RuntimeError('Isolated policy worker disconnected') from error

    def abort(self):
        # Do not acquire the inference lock: another thread may be waiting for
        # this worker. This process owns only model/network resources.
        self._closed.set()
        with self._close_lock:
            process = self._process
            if process.pid is not None:
                if self._worker_alive():
                    process.terminate()
                process.join(.5)
                if self._worker_alive():
                    process.kill()
                    process.join(.5)
                if self._worker_alive():
                    raise RuntimeError('Isolated policy worker did not stop')
                # A native library may reap SIGCHLD itself. In that case
                # waitpid/Process.is_alive cannot recover an exit status, but
                # EOF on this child's dedicated exit sentinel proves it exited.
                # Remove only this proven-dead owned child; do not invent a code.
                from multiprocessing.process import _children
                _children.discard(process)
            self._pipe.close()

    close = abort

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.abort()

    def _worker_alive(self):
        return self._process.pid is not None and not wait_handles([self._process.sentinel], timeout=0)

    def describe(self):
        return dict(isolated=True, start_method='spawn', pid=self._process.pid,
                    running=bool(self._worker_alive()), jpeg_decode_in_worker=True,
                    websocket_serialization_in_worker=True, worker_runtime=self._worker_runtime)


class ProcessTransportFactory:
    def __init__(self, factory):
        self.factory = factory

    def __call__(self):
        return ProcessTransport(self.factory)
