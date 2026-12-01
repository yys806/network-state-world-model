#!/usr/bin/env bash
# 0.5.6 缺席实现诊断启动器（同 run_inference_wsl.sh 的 libusb 处理）
set -euo pipefail
REPO=/mnt/d/shen/PKU/PIJWM
export LD_LIBRARY_PATH=$REPO/.syslib:${LD_LIBRARY_PATH:-}
cd "$REPO"
exec "$REPO/.venv/bin/python" code/scripts/b3_absence_diag.py
