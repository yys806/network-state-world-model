#!/bin/bash
# PIJWM on AutoDL：环境安装（Python 3.8 镜像 + torch 2.0.0 + cu118 预装）
# 用法：bash setup_env.sh 2>&1 | tee /root/setup_env.log
set -u
LOG=/root/setup_env.log
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
REPO=https://github.com/taco-group/AirV2X-Perception.git
CODE=/root/code

echo "===== START $(date '+%F %T')" | tee -a "$LOG"

# 1) 代码
if [ ! -d "$CODE/.git" ]; then
  git clone --depth 1 "$REPO" "$CODE" 2>&1 | tail -3 | tee -a "$LOG"
else
  echo "代码已存在，跳过 clone" | tee -a "$LOG"
fi

# 2) 依赖（torch 2.0.0+cu118 镜像已自带，不动它）
pip install -i "$TUNA" \
  "numpy==1.26.4" "opencv-python-headless==4.9.0.80" "scipy==1.11.4" \
  "matplotlib==3.8.4" "scikit-image==0.22.0" "numba==0.59.1" "pillow==10.4.0" \
  "PyYAML==6.0.2" "cython==3.0.11" "tqdm==4.66.5" "easydict==1.13" \
  "tensorboardX==2.6.2.2" "shapely==2.0.6" "einops==0.8.0" \
  "safetensors==0.4.5" "icecream==2.1.3" 2>&1 | tail -4 | tee -a "$LOG"

# 3) timm 单独 --no-deps（否则 pip 想换 torch）
pip install --no-deps "timm==0.9.16" -i "$TUNA" 2>&1 | tail -2 | tee -a "$LOG"

# 4) spconv cu118 预编译轮子（免 nvcc）
pip install "spconv-cu118==2.3.8" -i "$TUNA" 2>&1 | tail -3 | tee -a "$LOG"

# 5) open3d（评测要用）
pip install "open3d==0.18.0" -i "$TUNA" 2>&1 | tail -3 | tee -a "$LOG"

# 6) 编译 box_overlaps 的 CUDA 扩展
cd "$CODE" && python opencood/utils/setup.py build_ext --inplace 2>&1 | tail -4 | tee -a "$LOG"
python setup.py develop 2>&1 | tail -3 | tee -a "$LOG"

# 7) 自检
echo "----- 自检 -----" | tee -a "$LOG"
python - <<'PY' 2>&1 | tee -a "$LOG"
mods = ["torch","torchvision","numpy","spconv","open3d","cv2","yaml","easydict",
        "tensorboardX","shapely","einops","timm","icecream","skimage","numba","scipy","matplotlib"]
bad = []
for m in mods:
    try:
        mod = __import__(m)
        print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        bad.append(m); print("FAIL", m, type(e).__name__, str(e)[:70])
import torch
print("cuda_avail", torch.cuda.is_available(), "| dev", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("FAILED_MODULES", bad)
PY

echo "===== DONE $(date '+%F %T')" | tee -a "$LOG"
echo "ENV_DONE" | tee -a "$LOG"
