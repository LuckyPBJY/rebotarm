#!/usr/bin/env bash
set -euo pipefail
rtc_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
# Constrain only this test subprocess: login hosts may expose hundreds of CPUs
# while imposing a much smaller per-user thread limit.
exec "${rtc_root}/../run_openpi.sh" -c '
import os, sys
if hasattr(os, "sched_getaffinity"):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
import pytest
sys.exit(pytest.main(["tests/rtc", "-q", "--disable-warnings", *sys.argv[1:]]))
' "$@"
