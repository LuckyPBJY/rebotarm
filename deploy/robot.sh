#!/usr/bin/env bash
set -euo pipefail
export NUMPY_MADVISE_HUGEPAGE=0
fruit_robot_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /home/fsh/miniconda3/envs/xrteleop/bin/python -u "$fruit_robot_root/scripts/robot.py" "$@"
