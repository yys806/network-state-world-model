#!/bin/bash
# AirV2X 下载守护：hf-mirror 的签名链接只有 1 小时有效期，
# aria2 会缓存重定向后的 CAS 地址，过期后全部 403。
# 对策：每 40 分钟重启一轮 aria2，让它重新拿签名；断点续传不丢进度。
BASE="https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
DEST="/mnt/data/airv2x_raw"
cd "$DEST" || exit 1
log() { echo "[$(date '+%F %T')] $*"; }

TRAIN="aa ab ac ad ae af ag ah"
VAL="aa ab ac ad"

launch() {
  for p in $TRAIN; do
    f="train.tgz.part-$p"
    [ -f "$f" ] && [ ! -f "$f.aria2" ] && continue
    aria2c -x16 -s16 -k16M --file-allocation=none --retry-wait=5 --max-tries=0 \
      --auto-file-renaming=false --console-log-level=error --summary-interval=600 \
      -d "$DEST" -o "$f" "$BASE/train/$f" >> "$DEST/train-$p.log" 2>&1 &
    sleep 0.5
  done
  for p in $VAL; do
    f="val.tgz.part-$p"
    [ -f "$f" ] && [ ! -f "$f.aria2" ] && continue
    aria2c -x16 -s16 -k16M --file-allocation=none --retry-wait=5 --max-tries=0 \
      --auto-file-renaming=false --console-log-level=error --summary-interval=600 \
      -d "$DEST" -o "$f" "$BASE/val/$f" >> "$DEST/val-$p.log" 2>&1 &
    sleep 0.5
  done
}

ROUND=0
while [ $ROUND -lt 80 ]; do
  ROUND=$((ROUND+1))
  LEFT=$(ls "$DEST"/*.aria2 2>/dev/null | wc -l)
  if [ "$LEFT" -eq 0 ]; then
    log "没有未完成分片了，守护退出"
    break
  fi
  log "=== 第 $ROUND 轮启动（未完成 $LEFT 片）==="
  launch
  sleep 1200        # 20 分钟重取签名，尽量贴近峰值速度
  pkill -f "aria2c.*airv2x_raw" 2>/dev/null
  sleep 5
  B=$(du -cB1 "$DEST"/*.part-* 2>/dev/null | tail -1 | cut -f1)
  log "本轮结束，已下 $(( ${B:-0}/1000000000 )) GB，未完成 $(ls "$DEST"/*.aria2 2>/dev/null | wc -l) 片"
done

log "=== 守护结束 ==="
sleep 10
LEFT=$(ls "$DEST"/*.aria2 2>/dev/null | wc -l)
B=$(du -cB1 "$DEST"/*.part-* 2>/dev/null | tail -1 | cut -f1)
if [ "$LEFT" -eq 0 ]; then
  log "✅ 全部完成，总计 $(( ${B:-0}/1000000000 )) GB"
else
  log "⚠️ 仍有 $LEFT 片未完成，总计 $(( ${B:-0}/1000000000 )) GB"
fi
