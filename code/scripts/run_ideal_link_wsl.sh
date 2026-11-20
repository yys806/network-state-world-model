#!/usr/bin/env bash
# 任务 B1/B2 启动器（WSL 专用）：跑 airv2x_ideal_link.py
set -euo pipefail

REPO=/mnt/d/shen/PKU/PIJWM
AIRD=/mnt/d/hermes-yan/cache/airv2x-repo

export LD_LIBRARY_PATH=$REPO/.syslib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AIRD:${PYTHONPATH:-}
export OMP_NUM_THREADS=8

cd "$REPO"
exec "$REPO/.venv/bin/python" "$REPO/code/scripts/airv2x_ideal_link.py" "$@"
