#!/bin/bash
# PIJWM on AutoDL：只下载 val（推理用，不训检测器），流式解压
# 实例 pro-795871727c54：系统盘 30 GB（只放代码与环境）；/root/autodl-fs 200 GB（空 171 GB，读写约 100 MB/s）
#
# 为什么流式：val 的 4 个分片是同一条 gzip 流的字节切片（aa→ad），不能单独解压。
# 一片 32 GB，喂进命名管道后立刻删除，峰值约 64 GB。
# 解压只保留 pcd/yaml/pkl/map，跳过 camera 与 depth 的 png（占 78% 字节）。
#
# 用法：bash /root/dl_val2.sh 2>&1 | tee /root/dl_val.log
set -u -o pipefail

BASE=https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main/val
ROOT=/root/autodl-fs
TMP=$ROOT/val_raw
OUT=$ROOT/airv2x
FIFO=$ROOT/stream.fifo
LOG=/root/dl_val.log
UA="Mozilla/5.0"

mkdir -p "$TMP" "$OUT"
rm -f "$FIFO"; mkfifo "$FIFO"

echo "===== START $(date '+%F %T')" | tee -a "$LOG"
df -h "$ROOT" | tail -1 | tee -a "$LOG"

(
  for p in aa ab ac ad; do
    f="$TMP/val.tgz.part-$p"
    echo "[$(date '+%T')] 下载 part-$p ..." | tee -a "$LOG"
    curl -sL -A "$UA" -C - --retry 10 --retry-delay 5 --retry-all-errors \
         --connect-timeout 30 -o "$f" "$BASE/val.tgz.part-$p"
    rc=$?
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    echo "[$(date '+%T')] part-$p 完成 rc=$rc size=$sz" | tee -a "$LOG"
    if [ "$rc" -ne 0 ] || [ "$sz" -lt 1000000000 ]; then
      echo "[FATAL] part-$p 不完整，停止（重跑会续传）" | tee -a "$LOG"
      rm -f "$FIFO"; exit 1
    fi
    cat "$f" > "$FIFO"
    rm -f "$f"
    echo "[$(date '+%T')] part-$p 已灌入并删除" | tee -a "$LOG"
    df -h "$ROOT" | tail -1 | tee -a "$LOG"
  done
) &
FEED=$!

pigz -dc -p 6 < "$FIFO" | tar -x -C "$OUT" \
    --exclude='*_camera.png' --exclude='*_depth.png'
RC=$?

wait $FEED 2>/dev/null || true
rm -f "$FIFO"

echo "[$(date '+%F %T')] 解压结束 rc=$RC" | tee -a "$LOG"
du -sh "$OUT"/* 2>/dev/null | tee -a "$LOG"
find "$OUT" -name '*.pcd' | wc -l | tee -a "$LOG"
df -h "$ROOT" | tail -1 | tee -a "$LOG"
echo "VAL_DONE rc=$RC" | tee -a "$LOG"
