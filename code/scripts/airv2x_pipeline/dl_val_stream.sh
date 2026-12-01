#!/bin/bash
# PIJWM on AutoDL：只下载 val（推理用，不训检测器），流式解压，磁盘峰值约 64 GB
#
# 为什么必须流式：val 的 4 个分片是同一条 gzip 流的字节切片（aa→ad），
# 不能单独解压；全下下来要 117 GB，盘放不下。
# 做法：每次只落一片到临时盘（32 GB），喂进命名管道后立刻删除，
# 解压输出只保留 pcd/yaml/pkl/map，跳过 camera 与 depth 的 png。
#
# 用法：bash dl_val_stream.sh 2>&1 | tee /root/dl_val.log
set -u -o pipefail

BASE=https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main/val
TMP=/root/autodl-tmp/val_raw      # 临时盘（50 GB 免费数据盘），只放一片
OUT=/root/airv2x                   # 解压目标（系统盘）
FIFO=/root/autodl-tmp/stream.fifo
LOG=/root/dl_val.log
UA="Mozilla/5.0"

mkdir -p "$TMP" "$OUT"
rm -f "$FIFO"; mkfifo "$FIFO"

echo "===== START $(date '+%F %T')" | tee -a "$LOG"
df -h /root /root/autodl-tmp | grep -vE 'tmpfs' | tee -a "$LOG"

# 喂料端：逐片下载（可续传）→ 灌进 fifo → 删掉
(
  for p in aa ab ac ad; do
    f="$TMP/val.tgz.part-$p"
    echo "[$(date '+%T')] 下载 part-$p ..." | tee -a "$LOG"
    curl -sL -A "$UA" -C - --retry 8 --retry-delay 5 --retry-all-errors \
         --connect-timeout 30 -o "$f" "$BASE/val.tgz.part-$p"
    rc=$?
    sz=$(stat -c%s "$f" 2>/dev/null || echo 0)
    echo "[$(date '+%T')] part-$p 完成 rc=$rc size=$sz" | tee -a "$LOG"
    if [ "$rc" -ne 0 ] || [ "$sz" -lt 1000000000 ]; then
      echo "[FATAL] part-$p 下载不完整，停止（可重跑续传）" | tee -a "$LOG"
      rm -f "$FIFO"; exit 1
    fi
    cat "$f" > "$FIFO"
    rm -f "$f"
    echo "[$(date '+%T')] part-$p 已灌入并删除，剩余空间：" | tee -a "$LOG"
    df -h /root | tail -1 | tee -a "$LOG"
  done
) &
FEED=$!

# 消费端：解压（跳过相机与深度图，保留 pcd/yaml/pkl/map）
pigz -dc -p 4 < "$FIFO" | tar -x -C "$OUT" \
    --exclude='*_camera.png' --exclude='*_depth.png'
RC=$?

wait $FEED 2>/dev/null || true
rm -f "$FIFO"

echo "[$(date '+%F %T')] 解压结束 rc=$RC" | tee -a "$LOG"
du -sh "$OUT"/* 2>/dev/null | tee -a "$LOG"
find "$OUT" -name '*.pcd' | wc -l | tee -a "$LOG"
echo "VAL_DONE rc=$RC" | tee -a "$LOG"
