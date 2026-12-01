#!/bin/bash
# PIJWM AirV2X 环境安装 v2：torch 用阿里云镜像下的本地轮子（官方源在国内会卡死）
set -u
LOG=/root/env_install2.log
VENV=/root/venv
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple

echo "===== START $(date '+%F %T')" >> "$LOG"
source "$VENV/bin/activate"
python -V >> "$LOG" 2>&1

# torchvision 0.16.2+cu118（小包，curl 直下）
cd /root/whl
if [ ! -f torchvision.whl ]; then
  curl -sL -A 'Mozilla/5.0' -o torchvision.whl \
    'https://mirrors.aliyun.com/pytorch-wheels/cu118/torchvision-0.16.2+cu118-cp310-cp310-linux_x86_64.whl' \
    >> "$LOG" 2>&1
fi
ls -la /root/whl/*.whl >> "$LOG" 2>&1

pip install --no-deps /root/whl/torch.whl >> "$LOG" 2>&1 \
  && echo "[OK] torch" >> "$LOG" || echo "[FAIL] torch" >> "$LOG"

pip install /root/whl/torchvision.whl -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] torchvision" >> "$LOG" || echo "[FAIL] torchvision"

# torch 的运行期依赖（--no-deps 装的，手动补齐）
pip install filelock typing-extensions sympy networkx jinja2 fsspec \
  -i "$TUNA" >> "$LOG" 2>&1 && echo "[OK] torch deps" >> "$LOG"

# numpy 必须 <2：numpy 2.x 删了 np.Inf，OpenCOOD 会炸
pip install "numpy==1.26.4" -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] numpy" >> "$LOG" || echo "[FAIL] numpy"

# spconv 2.3.8 cu118 预编译轮子
pip install spconv-cu118==2.3.8 -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] spconv" >> "$LOG" || echo "[FAIL] spconv"

# 其余依赖
pip install easydict numba opencv-python-headless matplotlib scipy scikit-image tqdm \
  PyYAML cython tensorboardX shapely einops efficientnet_pytorch safetensors timm icecream \
  -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] deps" >> "$LOG" || echo "[FAIL] deps"

pip install open3d==0.18.0 -i "$TUNA" >> "$LOG" 2>&1 \
  && echo "[OK] open3d" >> "$LOG" || echo "[FAIL] open3d"

# 自检
python - <<'PY' >> "$LOG" 2>&1
import torch, numpy, spconv
print("torch", torch.__version__, "cuda_avail", torch.cuda.is_available())
print("numpy", numpy.__version__)
print("spconv", spconv.__version__)
PY

echo "===== DONE $(date '+%F %T')" >> "$LOG"
echo "ENV_DONE" >> "$LOG"
