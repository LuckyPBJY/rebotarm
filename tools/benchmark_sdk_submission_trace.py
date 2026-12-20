#!/usr/bin/env python3
"""Measure trace formatting/IPC with fake motors at 50Hz; no device or SDK I/O."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1] / 'xr_teleop/rebot_b601_teleop'
sys.path.insert(0, str(PACKAGE))
from rebot_b601_teleop.sdk_submission_trace import SDKSubmissionTrace, TracedMotor, TRACE_HEADER
from rebot_b601_teleop.async_telemetry import AsyncTelemetry


class FakeMotor:
    def send_mit(self, *args):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--ticks', type=int, default=100)
    args = ap.parse_args()
    if args.ticks < 10:
        ap.error('At least ten fake ticks required')
    args.output.mkdir(parents=True, exist_ok=True)
    sink = AsyncTelemetry(args.output / 'SYNTHETIC_sdk_submissions.csv', TRACE_HEADER,
                          capacity=4096, comment='# SYNTHETIC: fake motors, no device opened\n')
    trace = SDKSubmissionTrace(sink)
    motors = [FakeMotor() for _ in range(7)]
    wrappers = [TracedMotor(m, trace, 'synthetic', i + 1, i + 1, 'FAKE') for i, m in enumerate(motors)]
    command = (.12345678901234566, .02, 33., 20., -4.123456789012345)
    baseline, traced = [], []
    deadline = time.monotonic()
    try:
        for _ in range(args.ticks):
            begin = time.perf_counter_ns()
            for motor in motors:
                motor.send_mit(*command)
            baseline.append(time.perf_counter_ns() - begin)
            begin = time.perf_counter_ns()
            for motor in wrappers:
                motor.send_mit(*command)
            traced.append(time.perf_counter_ns() - begin)
            deadline += .02
            time.sleep(max(0., deadline - time.monotonic()))
    finally:
        sink.close()
    if trace.error or sink.error or sink.written != args.ticks * 7:
        raise RuntimeError('Incomplete synthetic trace: ' + str((trace.error, sink.error, sink.written)))
    source = Path(__file__)
    report = dict(
        physical_measurement=False, hardware_accessed=False, actual_sdk_called=False,
        controller_stability_qualified=False, fake_ticks=args.ticks, call_count=trace.observed,
        rows_written=sink.written, target_tick_rate_hz=50,
        seven_plain_noop_calls_us_p50_p95_max=np.percentile(np.array(baseline) / 1000., [50, 95, 100]).tolist(),
        seven_traced_noop_calls_including_process_queue_us_p50_p95_max=np.percentile(np.array(traced) / 1000., [50, 95, 100]).tolist(),
        source_sha256={str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in (source, PACKAGE / 'rebot_b601_teleop/sdk_submission_trace.py',
                                    PACKAGE / 'rebot_b601_teleop/async_telemetry.py')},
        limitations=['No real SDK/serial calls or feedback workload; this does not certify live control timing.',
                     'Includes process-queue overhead, formatting and local process scheduling in this run.'])
    (args.output / 'benchmark.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
