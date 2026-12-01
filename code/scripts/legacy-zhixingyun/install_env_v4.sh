#!/bin/bash
set -u
LOG=/root/env_install4.log
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
cd /root/whl
source /root/venv/bin/activate

echo "===== START $(date '+%F %T')" >> "$LOG"

# 约束文件：禁止 pip 把 cu118 的 torch 升成 cu126/cu13 版本（前面已发生过一次）
cat > /root/whl/constraints.txt <<'EOF'
torch==2.1.2+cu118
torchvision==0.16.2+cu118
numpy==1.26.4
EOF

pip install -c /root/whl/constraints.txt \
  easydict numba opencv-python-headless matplotlib scipy scikit-image tqdm \
  PyYAML cython tensorboardX shapely einops safetensors timm icecream pillow \
  -i "$TUNA" >> "$LOG" 2>&1 && echo "[OK] deps" >> "$LOG" || echo "[FAIL] deps" >> "$LOG"

# efficientnet_pytorch 会拉 torch，单独 --no-deps
pip install --no-deps efficientnet_pytorch -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] efficientnet" >> "$LOG" || echo "[FAIL] efficientnet" >> "$LOG"

pip install --no-deps './torchvision-0.16.2+cu118-cp310-cp310-linux_x86_64.whl' >> "$LOG" 2>&1 \
  && echo "[OK] torchvision" >> "$LOG" || echo "[FAIL] torchvision" >> "$LOG"

pip install -c /root/whl/constraints.txt open3d==0.18.0 -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] open3d" >> "$LOG" || echo "[FAIL] open3d"

python - <<'PY' >> "$LOG" 2>&1
for m in ["torch","torchvision","numpy","spconv","open3d","cv2","yaml","easydict","tensorboardX","shapely","einops","timm","icecream","skimage","numba","scipy","matplotlib"]:
    try:
        mod = __import__(m)
        print("OK ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("FAIL", m, type(e).__name__, str(e)[:80])
import torch
print("cuda_avail", torch.cuda.is_available())
PY

echo "===== DONE $(date '+%F %T')" >> "$LOG"
echo "ENV_DONE" >> "$LOG"
