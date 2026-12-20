"""Bounded, owner-thread-only diagnostic reads of J3 p_m and xout.

Each value has its own host request interval. Sequential register replies are
not simultaneous motor samples. No interpolation or cached-value replacement.
"""
import math

HEADER = 'query_id,host_start_ns,host_end_ns,phase,leg,rid,name,value,error,nearest_native_read_end_ns,nearest_native_decoder_lower_ns,nearest_native_decoder_upper_ns,nearest_native_q,nearest_native_v,nearest_native_tau\n'


class PositionObserver:
    def __init__(self, motor, writer, clock):
        self.motor, self.writer, self.clock = motor, writer, clock
        self.count = self.failures = self.skipped = 0
        self.max_duration_ns = 0
        self.error = None

    def observe(self, owner, tick_start):
        if owner.released or owner.release_failed or owner.release_requested.is_set():
            return
        # A single 4ms bounded request must fit in the remaining control slot.
        # Missed opportunities are counted, never filled with another value.
        if self.clock() - tick_start >= 15_000_000:
            self.skipped += 1
            return
        rid, name = ((80, 'p_m'), (81, 'xout'))[self.count % 2]
        start = self.clock(); value = float('nan'); error = ''
        try:
            value = float(self.motor.get_register_f32(rid, 4))
            if not math.isfinite(value):
                raise ValueError('Nonfinite position register')
        except Exception as failure:
            value = float('nan')
            error = (type(failure).__name__ + ':' + str(failure)).replace(',', ';').replace('\n', ' ')
            self.failures += 1
        end = self.clock(); self.count += 1
        self.max_duration_ns = max(self.max_duration_ns, end - start)
        f = owner.frame
        row = [self.count, start, end, owner.phase, owner.probe.index if owner.probe else -1,
               rid, name, format(value, '.17g'), error, f.read_end_ns if f else 0,
               int(f.decoded_time_lower_ns[2]) if f else -1,
               int(f.decoded_time_upper_ns[2]) if f else -1,
               *[format(float(getattr(f, field)[2]), '.17g') if f else 'nan'
                 for field in ('position', 'velocity', 'torque')]]
        if not self.writer.submit(row):
            self.error = str(self.writer.error or 'Position diagnostic writer rejected row')

    def poll_error(self):
        poll = getattr(self.writer, '_poll', None)
        if poll is not None:
            poll()
        return self.error or self.writer.error
