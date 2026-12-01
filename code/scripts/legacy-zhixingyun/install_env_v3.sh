#!/bin/bash
set -u
LOG=/root/env_install3.log
cd /root/whl
source /root/venv/bin/activate

echo "===== START $(date '+%F %T')" >> "$LOG"

# 文件名必须保持 PEP427 规范，否则 pip 报 Invalid wheel filename
pip install --no-deps './torch-2.1.2+cu118-cp310-cp310-linux_x86_64.whl' >> "$LOG" 2>&1 \
  && echo "[OK] torch" >> "$LOG" || echo "[FAIL] torch" >> "$LOG"

pip install --no-deps './torchvision-0.16.2+cu118-cp310-cp310-linux_x86_64.whl' >> "$LOG" 2>&1 \
  && echo "[OK] torchvision" >> "$LOG" || echo "[FAIL] torchvision" >> "$LOG"

TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
pip install spconv-cu118==2.3.8 -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] spconv" >> "$LOG" || echo "[FAIL] spconv" >> "$LOG"

pip install easydict numba opencv-python-headless matplotlib scipy scikit-image tqdm \
  PyYAML cython tensorboardX shapely einops efficientnet_pytorch safetensors timm icecream \
  -i "$TUNA" >> "$LOG" 2>&1 && echo "[OK] deps" >> "$LOG" || echo "[FAIL] deps" >> "$LOG"

pip install open3d==0.18.0 -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] open3d" >> "$LOG" || echo "[FAIL] open3d"

python - <<'PY' >> "$LOG" 2>&1
import torch, numpy
print("torch", torch.__version__, "cuda_avail", torch.cuda.is_available())
print("numpy", numpy.__version__)
try:
    import spconv
    print("spconv", spconv.__version__)
except Exception as e:
    print("spconv FAIL:", e)
PY

echo "===== DONE $(date '+%F %T')" >> "$LOG"
echo "ENV_DONE" >> "$LOG"
