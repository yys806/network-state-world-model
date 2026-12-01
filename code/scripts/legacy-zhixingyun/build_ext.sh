#!/bin/bash
set -u
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
LOG=/root/build_ext.log
cd /root/code
source /root/venv/bin/activate

echo "===== START $(date '+%F %T')" >> "$LOG"
nvcc --version | tail -2 >> "$LOG" 2>&1

# bbx iou cuda 扩展
python opencood/utils/setup.py build_ext --inplace >> "$LOG" 2>&1 \
  && echo "[OK] utils.box_overlaps" >> "$LOG" || echo "[FAIL] utils.box_overlaps" >> "$LOG"

# FPVRCNN 的 iou_loss 依赖（roiaware_pool3d）
python opencood/pcdet_utils/setup.py build_ext --inplace >> "$LOG" 2>&1 \
  && echo "[OK] pcdet_utils" >> "$LOG" || echo "[FAIL] pcdet_utils" >> "$LOG"

python - <<'PY' >> "$LOG" 2>&1
try:
    from opencood.utils import box_overlaps
    print("import box_overlaps OK")
except Exception as e:
    print("import box_overlaps FAIL:", e)
try:
    from opencood.pcdet_utils.roiaware_pool3d import roiaware_pool3d_cuda
    print("import roiaware_pool3d_cuda OK")
except Exception as e:
    print("import roiaware_pool3d_cuda FAIL:", e)
PY

echo "===== DONE $(date '+%F %T')" >> "$LOG"
echo "BUILD_DONE" >> "$LOG"
