#!/bin/bash
# AirV2X 正式下载：12 个分片全并发，断点续传
# 用法: nohup bash /root/dl_all.sh > /root/dl_all.log 2>&1 &
BASE="https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
DEST="/mnt/data/airv2x_raw"
mkdir -p "$DEST"
cd "$DEST" || exit 1

log() { echo "[$(date '+%F %T')] $*"; }

log "=== 启动 12 分片并发下载 ==="
for p in aa ab ac ad ae af ag ah; do
  if [ -s "train.tgz.part-$p" ] && [ "$(stat -c%s "train.tgz.part-$p")" -eq 32212254720 ]; then
    log "跳过已完成 train-$p"; continue
  fi
  aria2c -x16 -s16 -k1M --file-allocation=none --retry-wait=10 --max-tries=0 \
    --auto-file-renaming=false --console-log-level=warn --summary-interval=300 \
    -d "$DEST" -o "train.tgz.part-$p" "$BASE/train/train.tgz.part-$p" \
    >> "$DEST/train-$p.log" 2>&1 &
  sleep 1
done

for p in aa ab ac ad; do
  if [ -s "val.tgz.part-$p" ]; then
    log "跳过已存在 val-$p（大小待校验）"
  fi
  aria2c -x16 -s16 -k1M --file-allocation=none --retry-wait=10 --max-tries=0 \
    --auto-file-renaming=false --console-log-level=warn --summary-interval=300 \
    -d "$DEST" -o "val.tgz.part-$p" "$BASE/val/val.tgz.part-$p" \
    >> "$DEST/val-$p.log" 2>&1 &
  sleep 1
done

log "已启动，等待全部结束"
wait
log "=== 全部下载进程结束 ==="
ls -lh "$DEST"/*.part-* 2>/dev/null | awk '{print $9, $5}'
df -h /mnt/data | tail -1
