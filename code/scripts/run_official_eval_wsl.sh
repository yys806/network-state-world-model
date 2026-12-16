#!/usr/bin/env bash
# 0.2.8 官方评估器锁定核对
set -euo pipefail
REPO=/mnt/d/shen/PKU/PIJWM
REPO2="${AIRV2X_REPO:-/mnt/d/shen/PKU/PIJWM/code/artifacts/audit/airv2x-reference/e4f233abd069}"
export LD_LIBRARY_PATH=$REPO/.syslib:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$REPO2:${PYTHONPATH:-}
export OMP_NUM_THREADS=8
cd "$REPO"
exec "$REPO/.venv/bin/python" "$REPO/code/scripts/official_eval_check.py" "$@"
