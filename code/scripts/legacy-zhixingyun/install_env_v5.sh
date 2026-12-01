#!/bin/bash
set -u
LOG=/root/env_install5.log
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
cd /root/whl
source /root/venv/bin/activate

echo "===== START $(date '+%F %T')" >> "$LOG"

cat > /root/whl/constraints.txt <<'EOF'
torch==2.1.2+cu118
torchvision==0.16.2+cu118
numpy==1.26.4
EOF

# 全部锁版本，避免 pip 回溯（numpy<2 与新版 opencv/scikit-image 要求 numpy>=2 冲突）
pip install -c /root/whl/constraints.txt \
  "opencv-python-headless==4.9.0.80" \
  "scipy==1.11.4" \
  "matplotlib==3.8.4" \
  "scikit-image==0.22.0" \
  "numba==0.59.1" \
  "pillow==10.4.0" \
  "PyYAML==6.0.2" "cython==3.0.11" "tqdm==4.66.5" "easydict==1.13" \
  "tensorboardX==2.6.2.2" "shapely==2.0.6" "einops==0.8.0" \
  "safetensors==0.4.5" "timm==0.9.16" "icecream==2.1.3" \
  -i "$TUNA" >> "$LOG" 2>&1 && echo "[OK] deps" >> "$LOG" || echo "[FAIL] deps" >> "$LOG"

pip install --no-deps efficientnet_pytorch==0.7.1 -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] efficientnet" >> "$LOG" || echo "[FAIL] efficientnet" >> "$LOG"

pip install --no-deps './torchvision-0.16.2+cu118-cp310-cp310-linux_x86_64.whl' >> "$LOG" 2>&1 \
  && echo "[OK] torchvision" >> "$LOG" || echo "[FAIL] torchvision" >> "$LOG"

pip install -c /root/whl/constraints.txt "open3d==0.18.0" -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] open3d" >> "$LOG" || echo "[FAIL] open3d"

python - <<'PY' >> "$LOG" 2>&1
for m in ["torch","torchvision","numpy","spconv","open3d","cv2","yaml","easydict","tensorboardX","shapely","einops","timm","icecream","skimage","numba","scipy","matplotlib"]:
    try:
        mod = __import__(m)
        print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAIL", m, type(e).__name__, str(e)[:80])
import torch
print("cuda_avail", torch.cuda.is_available())
PY

echo "===== DONE $(date '+%F %T')" >> "$LOG"
echo "ENV_DONE" >> "$LOG"
