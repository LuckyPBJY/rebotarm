#!/usr/bin/env bash
set -euo pipefail
export NUMPY_MADVISE_HUGEPAGE=0
fruit_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
unset PYTHONHOME PYTHONPATH CUDA_HOME CUDA_PATH JAX_PLATFORM_NAME
export LD_LIBRARY_PATH="$fruit_root/runtime/python/lib${FRUIT_EXTRA_LIBRARY_PATH:+:$FRUIT_EXTRA_LIBRARY_PATH}"
if [[ ! -f "$fruit_root/runtime/relocated_root.txt" ]] \
    || [[ "$(cat "$fruit_root/runtime/relocated_root.txt")" != "$fruit_root" ]]; then
    "$fruit_root/runtime/python/bin/python3.11" -S "$fruit_root/scripts/relocate.py"
fi
export VIRTUAL_ENV="$fruit_root/runtime/venv"
export PYTHONPATH="$fruit_root:$fruit_root/code/openpi/src:$fruit_root/code/openpi/packages/openpi-client/src:$fruit_root/scripts"
export PATH="$VIRTUAL_ENV/bin:$fruit_root/runtime/python/bin:$VIRTUAL_ENV/lib/python3.11/site-packages/nvidia/cuda_nvcc/bin:$PATH"
export OPENPI_DATA_HOME="$fruit_root/assets/openpi-cache"
export HF_HOME="$fruit_root/var/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export JAX_PLATFORMS="${FRUIT_JAX_PLATFORMS:-cuda}"
export JAX_ENABLE_X64=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.80}"
export OMP_NUM_THREADS="${FRUIT_CPU_THREADS:-1}" OPENBLAS_NUM_THREADS="${FRUIT_CPU_THREADS:-1}"
export OPENCV_FOR_THREADS_NUM=1
export MKL_NUM_THREADS="${FRUIT_CPU_THREADS:-1}" NUMEXPR_NUM_THREADS="${FRUIT_CPU_THREADS:-1}"
if [[ -z "${CUDA_VISIBLE_DEVICES+x}" ]]; then export CUDA_VISIBLE_DEVICES=0; fi
if [[ -n "${FRUIT_XLA_FLAGS:-}" ]]; then export XLA_FLAGS="$FRUIT_XLA_FLAGS"; else unset XLA_FLAGS; fi
mkdir -p "$fruit_root/var"
case "${1:-help}" in
    doctor) shift; exec "$VIRTUAL_ENV/bin/python" -u "$fruit_root/scripts/doctor.py" "$@" ;;
    serve) shift; exec "$VIRTUAL_ENV/bin/python" -u "$fruit_root/scripts/serve.py" "$@" ;;
    smoke) shift; exec "$VIRTUAL_ENV/bin/python" -u "$fruit_root/scripts/smoke.py" "$@" ;;
    client) shift; exec "$VIRTUAL_ENV/bin/python" -u "$fruit_root/scripts/client_once.py" "$@" ;;
    python) shift; exec "$VIRTUAL_ENV/bin/python" "$@" ;;
    *) printf '%s\n' 'Usage: ./run.sh doctor [--cpu] | smoke --policy baseline|rtc | serve --policy baseline|rtc | client | python ...'; exit 2 ;;
esac
