#!/usr/bin/env bash
# 任务 B1/B2 启动器（WSL 专用）：跑 airv2x_ideal_link.py
set -euo pipefail

REPO=/mnt/d/shen/PKU/PIJWM
AIRD="${AIRV2X_REPO:-/mnt/d/shen/PKU/PIJWM/code/artifacts/audit/airv2x-reference/e4f233abd069}"

export LD_LIBRARY_PATH=$REPO/.syslib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$AIRD:${PYTHONPATH:-}
export OMP_NUM_THREADS=8

cd "$REPO"
exec "$REPO/.venv/bin/python" "$REPO/code/scripts/airv2x_ideal_link.py" "$@"
