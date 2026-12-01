#!/bin/bash
# PIJWM AirV2X 环境安装（无卡实例上装，装好后再换 GPU 机型，环境随系统盘保留）
# 版本依据：本机 WSL 已验证 py3.10 + torch2.x + spconv2.3.8 + numpy1.26.4 能跑通 OpenCOOD
# 官方 INSTALL.md 要求 py3.7 + torch1.10.1+cu111，但 torch1.10 不支持 py3.10，且官方 spconv-cu113 与 cuda11.8 不匹配
set -u -o pipefail
LOG=/root/env_install.log
VENV=/root/venv

echo "===== START $(date '+%F %T')" >> "$LOG"

# 1) venv 建在数据盘，换 GPU 机型后还在
python3 -m venv "$VENV" >> "$LOG" 2>&1 || { echo "[FAIL] venv" >> "$LOG"; exit 1; }
source "$VENV/bin/activate"
python -V >> "$LOG" 2>&1

pip install -q --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple >> "$LOG" 2>&1
echo "[OK] pip $(pip -V | cut -d' ' -f2)" >> "$LOG"

# 2) torch cu118（4090PLUS 是 Ada 架构 sm_89，需要 cu118 及以上）
pip install torch==2.1.2 torchvision==0.16.2 \
  --index-url https://download.pytorch.org/whl/cu118 >> "$LOG" 2>&1 \
  && echo "[OK] torch" >> "$LOG" || echo "[FAIL] torch" >> "$LOG"

# 3) numpy 必须 <2（numpy 2.x 删了 np.Inf，OpenCOOD 会炸）
pip install "numpy==1.26.4" -i https://pypi.tuna.tsinghua.edu.cn/simple >> "$LOG" 2>&1 \
  && echo "[OK] numpy 1.26.4" >> "$LOG" || echo "[FAIL] numpy" >> "$LOG"

# 4) spconv 2.3.8 cu118 预编译轮子（免 nvcc 编译）
pip install spconv-cu118==2.3.8 -i https://pypi.tuna.tsinghua.edu.cn/simple >> "$LOG" 2>&1 \
  && echo "[OK] spconv" >> "$LOG" || echo "[FAIL] spconv" >> "$LOG"

# 5) 其余依赖（open3d 只留 headless 需要的最小集，评测要 open3d）
pip install easydict numba opencv-python-headless matplotlib scipy scikit-image tqdm PyYAML cython \
  tensorboardX shapely einops efficientnet_pytorch safetensors timm icecream \
  -i https://pypi.tuna.tsinghua.edu.cn/simple >> "$LOG" 2>&1 \
  && echo "[OK] deps" >> "$LOG" || echo "[FAIL] deps" >> "$LOG"

pip install open3d==0.18.0 -i https://pypi.tuna.tsinghua.edu.cn/simple >> "$LOG" 2>&1 \
  && echo "[OK] open3d" >> "$LOG" || echo "[FAIL] open3d" >> "$LOG"

# 6) 自检
python - <<'PY' >> "$LOG" 2>&1
import torch, numpy, spconv
print("torch", torch.__version__, "cuda_avail", torch.cuda.is_available())
print("numpy", numpy.__version__)
print("spconv", spconv.__version__)
PY

echo "===== DONE $(date '+%F %T')" >> "$LOG"
echo "ENV_DONE" >> "$LOG"
