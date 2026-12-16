#!/bin/bash
# 第 2 步按序跑：整源 → 同块 Top-K → 等花费配对
set -u
cd /mnt/d/shen/PKU/PIJWM
export LD_LIBRARY_PATH=/mnt/d/shen/PKU/PIJWM/.syslib
export PYTHONPATH="${AIRV2X_REPO:-/mnt/d/shen/PKU/PIJWM/code/artifacts/audit/airv2x-reference/e4f233abd069}"
PY=./.venv/bin/python
MD=/mnt/d/shen/PKU/PIJWM/code/artifacts/airv2x_minitest_model
ART=/mnt/d/shen/PKU/PIJWM/code/artifacts

echo "===== 1/3 整源 ====="
$PY code/scripts/airv2x_packet_baseline.py "$MD" --strategy whole --ratios 0.1,0.3,0.6 2>&1 | tail -8

echo "===== 2/3 同块 Top-K ====="
$PY code/scripts/airv2x_packet_baseline.py "$MD" --strategy block --ratios 0.1,0.3,0.6 2>&1 | tail -8

echo "===== 3/3 等花费配对 ====="
for r in 0.1 0.3 0.6; do
  F="$ART/whole_cells_$r.json"
  if [ -f "$F" ]; then
    echo "--- 等花费 @ $r ---"
    $PY code/scripts/airv2x_packet_baseline.py "$MD" --strategy block --equal_cost "$F" 2>&1 | tail -4
  else
    echo "缺 $F，跳过"
  fi
done

echo "===== 全部完成 ====="
