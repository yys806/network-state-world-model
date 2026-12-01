#!/bin/bash
# PIJWM on AutoDL v2：修掉三个坑
#   1) GitHub 直连 TLS 断 → 先开学术加速再 clone
#   2) Python 3.8 装不了 numpy 1.26.4（要求 3.9+）→ 降到 1.24.4
#   3) tuna 源没有 spconv-cu118 2.3.8（最高 2.3.6）→ 用 2.3.6
# 用法：bash /root/setup_env2.sh 2>&1 | tee /root/setup_env2.log
set -u
LOG=/root/setup_env2.log
TUNA=https://pypi.tuna.tsinghua.edu.cn/simple
REPO=https://github.com/taco-group/AirV2X-Perception.git
CODE=/root/code

echo "===== START $(date '+%F %T')" | tee -a "$LOG"
python -V | tee -a "$LOG"

# 1) 代码：先开学术加速，失败则换镜像
if [ ! -d "$CODE/opencood" ]; then
  source /etc/network_turbo 2>/dev/null || true
  for U in "$REPO" "https://ghproxy.net/$REPO" "https://gitclone.com/github.com/taco-group/AirV2X-Perception.git"; do
    echo "--- 试 $U" | tee -a "$LOG"
    rm -rf "$CODE"
    if git clone --depth 1 "$U" "$CODE" >>"$LOG" 2>&1; then
      echo "[OK] clone 成功：$U" | tee -a "$LOG"; break
    fi
    echo "[FAIL] $U" | tee -a "$LOG"
  done
fi
ls "$CODE/opencood" >/dev/null 2>&1 && echo "[OK] 代码就位" | tee -a "$LOG" || echo "[FATAL] 代码没拿到" | tee -a "$LOG"

# 2) 依赖（py38 兼容版本）
pip install -i "$TUNA" \
  "numpy==1.24.4" "opencv-python-headless==4.9.0.80" "scipy==1.10.1" \
  "matplotlib==3.7.5" "scikit-image==0.21.0" "numba==0.58.1" "pillow==10.4.0" \
  "PyYAML==6.0.2" "cython==3.0.11" "tqdm==4.66.5" "easydict==1.13" \
  "tensorboardX==2.6.2.2" "shapely==2.0.6" "einops==0.8.0" \
  "safetensors==0.4.5" "icecream==2.1.3" 2>&1 | tail -5 | tee -a "$LOG"

# 3) timm 单独 --no-deps
pip install --no-deps "timm==0.9.16" -i "$TUNA" 2>&1 | tail -2 | tee -a "$LOG"

# 4) spconv（tuna 最高 2.3.6）
pip install "spconv-cu118==2.3.6" -i "$TUNA" 2>&1 | tail -3 | tee -a "$LOG"

# 5) open3d
pip install "open3d==0.18.0" -i "$TUNA" 2>&1 | tail -3 | tee -a "$LOG"

# 6) 编译 CUDA 扩展
if [ -d "$CODE/opencood" ]; then
  cd "$CODE" && python opencood/utils/setup.py build_ext --inplace 2>&1 | tail -4 | tee -a "$LOG"
  python setup.py develop 2>&1 | tail -3 | tee -a "$LOG"
fi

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
print("cuda", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("FAILED_MODULES", bad)
PY

echo "===== DONE $(date '+%F %T')" | tee -a "$LOG"
echo "ENV_DONE" | tee -a "$LOG"
