"""One immutable epoch-to-monotonic mapping per controller process.
Camera workers receive this mapping from the parent instead of measuring their
own origins. This does not synchronize camera exposure hardware.
"""
import time


def sample_clock_origin():
    samples=[]
    for _ in range(7):
        before=time.monotonic_ns();epoch=time.time_ns();after=time.monotonic_ns()
        samples.append((after-before,epoch-(before+after)//2))
    uncertainty,offset=min(samples)
    return offset,(uncertainty+1)//2


EPOCH_MINUS_MONOTONIC_NS, CLOCK_ORIGIN_UNCERTAINTY_NS = sample_clock_origin()
