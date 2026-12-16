#!/usr/bin/env bash
# 计时探针一键跑：补齐 WSL 缺的 libusb（解包不改系统），跑 v1 再跑 v2。
set -e
WORK=/mnt/d/shen/PKU/PIJWM/code/artifacts/runtime/libusb_ldd
DEB=/mnt/d/shen/PKU/PIJWM/code/artifacts/runtime/libusb.deb
PY=/mnt/d/shen/PKU/PIJWM/.venv/bin/python
SCRIPTS=/mnt/d/shen/PKU/PIJWM/code/scripts

if [ ! -f "$WORK/usr/lib/x86_64-linux-gnu/libusb-1.0.so.0" ]; then
  mkdir -p /mnt/d/shen/PKU/PIJWM/code/artifacts/runtime
  ( cd /mnt/d/shen/PKU/PIJWM/code/artifacts/runtime && apt-get download libusb-1.0-0 >/dev/null 2>&1 )
  cp /mnt/d/shen/PKU/PIJWM/code/artifacts/runtime/libusb-1.0-0_*.deb "$DEB" 2>/dev/null || true
  mkdir -p "$WORK"
  dpkg-deb -x "$DEB" "$WORK"
fi
export LD_LIBRARY_PATH="$WORK/usr/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu"
cd "$SCRIPTS"
echo "=== V1 ==="
REP_FWD=1 "$PY" pijwm_timing_probe.py
echo "=== V2 ==="
"$PY" pijwm_timing_probe2.py
