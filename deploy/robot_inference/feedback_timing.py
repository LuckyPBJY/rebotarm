"""Keep the bounded native feedback call on the control thread's Python GIL.

CDLL normally releases the GIL, even when the Rust SDK itself does not need
Python. Another Python thread can then delay the return from a completed batch.
Only this already verified, callback-free symbol uses PYFUNCTYPE. Serial I/O,
the ABI, clock bounds and all acquisition deadlines remain in the original SDK
and reader. OS descheduling and actual native overruns must still be rejected.
"""
import ctypes as ct
import time


class FeedbackCallBoundary:
    def __init__(self, original):
        from motorbridge.abi import CState
        from rebot_b601_teleop.feedback_acquisition import _Batch, _Provenance
        expected = [ct.c_void_p, ct.POINTER(ct.c_uint16), ct.c_uint32,
            ct.c_uint32, ct.c_uint32, ct.POINTER(CState),
            ct.POINTER(_Provenance), ct.POINTER(_Batch)]
        if not isinstance(original, ct._CFuncPtr) or original.argtypes is None:
            raise TypeError('Feedback boundary requires a typed native C function')
        if original.restype is not ct.c_int32 or original.argtypes != expected:
            raise ValueError('Unexpected feedback batch function signature')
        address = ct.cast(original, ct.c_void_p).value
        if not address:
            raise ValueError('Feedback function pointer is null')
        # Retain the CDLL function (and its library) for the pointer's lifetime.
        self.original = original
        self._call = ct.PYFUNCTYPE(original.restype, *original.argtypes)(address)
        self.calls = 0
        self.last_wall_ns = self.last_cpu_ns = self.maximum_wall_ns = 0

    def __call__(self, *args):
        wall = time.monotonic_ns()
        cpu = time.thread_time_ns()
        try:
            return self._call(*args)
        finally:
            self.last_cpu_ns = time.thread_time_ns()-cpu
            self.last_wall_ns = time.monotonic_ns()-wall
            self.maximum_wall_ns = max(self.maximum_wall_ns, self.last_wall_ns)
            self.calls += 1

    def describe(self):
        return dict(mode='gil_held_native_feedback_only', calls=self.calls,
            last_wall_ms=self.last_wall_ns/1e6, last_thread_cpu_ms=self.last_cpu_ns/1e6,
            maximum_wall_ms=self.maximum_wall_ns/1e6,
            deadlines_changed=False, sdk_changed=False)


def protect_feedback_call(reader):
    """Install before device construction, never by reopening or replacing an SDK."""
    if isinstance(reader._read, FeedbackCallBoundary):
        return reader._read
    boundary = FeedbackCallBoundary(reader._read)
    reader._read = boundary
    return boundary


def feedback_fault_message(frame):
    if frame is None:
        return 'Feedback is incomplete'
    host = (frame.read_end_ns-frame.read_start_ns)/1e6
    native = frame.native_elapsed_ns/1e6
    text = (f'Feedback is incomplete: {", ".join(frame.issues)}; '
            f'host={host:.3f}ms, native={native:.3f}ms')
    if frame.acquisition_start_ns:
        total = (frame.acquisition_end_ns-frame.acquisition_start_ns)/1e6
        attempts = ', '.join(f'{(a.read_end_ns-a.read_start_ns)/1e6:.3f}' for a in frame.attempts)
        text += f'; total={total:.3f}ms, attempts_host_ms=[{attempts}]'
    io_end = getattr(frame, 'acquisition_io_end_ns', 0)
    if io_end:
        io = (io_end-frame.acquisition_start_ns)/1e6
        metadata = (frame.acquisition_end_ns-io_end)/1e6
        text += f'; io={io:.3f}ms, metadata={metadata:.3f}ms'
    return text
