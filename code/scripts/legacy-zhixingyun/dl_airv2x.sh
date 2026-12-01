#!/bin/bash
# AirV2X 下载 + 流式解压（无卡实例专用）
# 用法: bash dl_airv2x.sh train|val|test
set -uo pipefail

BASE="https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
DEST="/mnt/data/airv2x_raw"
OUT="/mnt/data/airv2x"
SPLIT="${1:-train}"

declare -A PARTS
PARTS[train]="aa ab ac ad ae af ag ah"
PARTS[val]="aa ab ac ad"
PARTS[test]="aa ab ac ad ae af ag ah ai aj"

mkdir -p "$DEST" "$OUT"

log() { echo "[$(date '+%F %T')] $*"; }

disk_guard() {
  avail=$(df --output=avail -BG /mnt/data | tail -1 | tr -dc '0-9')
  log "磁盘剩余 ${avail}G"
  if [ "$avail" -lt 15 ]; then
    log "!! 磁盘不足 15G，停止"
    exit 1
  fi
}

log "=== 开始下载 $SPLIT ==="
for p in ${PARTS[$SPLIT]}; do
  f="$SPLIT.tgz.part-$p"
  if [ -f "$DEST/$f" ]; then
    log "已存在，跳过: $f ($(du -h "$DEST/$f" | cut -f1))"
    continue
  fi
  disk_guard
  log "下载 $f"
  aria2c -x16 -s16 -k1M --file-allocation=none \
         --retry-wait=5 --max-tries=0 --auto-file-renaming=false \
         --console-log-level=warn --summary-interval=120 \
         -d "$DEST" -o "$f" "$BASE/$SPLIT/$f" || { log "!! 下载失败 $f"; exit 1; }
done

log "=== 下载完成，校验大小 ==="
ls -lh "$DEST"/${SPLIT}.tgz.part-* | awk '{print $9, $5}'

log "=== 开始流式解压（边解边删分片）==="
mkdir -p "$OUT"
( cd "$DEST" && for p in ${PARTS[$SPLIT]}; do
    f="$SPLIT.tgz.part-$p"
    [ -f "$f" ] && cat "$f" && rm -f "$f"
  done ) | tar -xz -C "$OUT" || { log "!! 解压失败"; exit 1; }

log "=== 完成 ==="
du -sh "$OUT"/* 2>/dev/null | head -20
df -h /mnt/data | tail -1
