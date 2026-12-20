#!/usr/bin/env python3
"""Isolate first-touch costs of the diagnostic buffer; never opens devices."""
import argparse
import gc
import json
import resource
import time
from pathlib import Path

import numpy as np


def vmstat():
    keys = {'compact_stall', 'compact_fail', 'compact_success', 'thp_fault_fallback', 'thp_fault_alloc'}
    return {k: int(v) for k, v in (line.split() for line in Path('/proc/vmstat').read_text().splitlines()) if k in keys}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repeat', type=int, default=3)
    args = p.parse_args()
    rows = []
    enabled = gc.isenabled()
    gc.disable()
    try:
        for repeat in range(args.repeat):
            for pre_touch in (False, True):
                a = np.empty((262144, 8), np.int64)
                v0 = vmstat(); r0 = resource.getrusage(resource.RUSAGE_SELF)
                begin = time.monotonic_ns()
                if pre_touch:
                    a.fill(0)
                prep_ms = (time.monotonic_ns()-begin)/1e6
                slow = []; maximum = 0.
                for start in range(0, len(a), 256):
                    before = vmstat(); rb = resource.getrusage(resource.RUSAGE_SELF)
                    wall, cpu = time.monotonic_ns(), time.thread_time_ns()
                    for i in range(start, start+256):
                        a[i] = (i, wall, cpu, 123456789, 4, 1, 0, 123456)
                    end, ce = time.monotonic_ns(), time.thread_time_ns()
                    duration = (end-wall)/1e6
                    maximum = max(maximum, duration)
                    after = vmstat(); ra = resource.getrusage(resource.RUSAGE_SELF)
                    delta = {k: after[k]-before[k] for k in before}
                    if duration > 3 or delta['compact_stall']:
                        slow.append(dict(row=start, address=int(a.ctypes.data)+start*64,
                            wall_ms=duration, cpu_ms=(ce-cpu)/1e6,
                            kernel_cpu_ms=(ra.ru_stime-rb.ru_stime)*1000,
                            minor_faults=ra.ru_minflt-rb.ru_minflt, vmstat_delta=delta))
                vf = vmstat(); rf = resource.getrusage(resource.RUSAGE_SELF)
                record = dict(repeat=repeat, pre_touch=pre_touch,
                    numpy_hugepage_madvise=bool(np._core.multiarray._get_madvise_hugepage()),
                    prep_ms=prep_ms, maximum_hot_write_chunk_ms=maximum,
                    vmstat_delta={k: vf[k]-v0[k] for k in v0},
                    kernel_cpu_ms=(rf.ru_stime-r0.ru_stime)*1000,
                    slow_chunks=slow)
                rows.append(record)
                print(json.dumps({k: v for k, v in record.items() if k != 'slow_chunks'}), flush=True)
                del a
    finally:
        if enabled:
            gc.enable()
    args.output.write_text(json.dumps(dict(hardware_accessed=False, cases=rows), indent=2)+'\n')


if __name__ == '__main__':
    main()
