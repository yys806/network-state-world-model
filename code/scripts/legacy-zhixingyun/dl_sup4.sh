#!/bin/bash
# v4 守护：11 文件全并行；每 20 分钟杀掉重开，规避签名 URL 过期导致的 403。
# 用 pidfile 防重复启动。
DEST="/mnt/data/airv2x_raw"
BASE="https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
PIDF=/root/dl_sup4.pid
LOG=/root/dl_sup4.log
cd "$DEST" || exit 1

log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "守护已在运行 pid=$(cat "$PIDF")"; exit 0
fi
echo $$ > "$PIDF"
log "=== 守护启动 pid=$$ ==="

TRAIN="aa ab ac ad ae af ag ah"
VAL="aa ab ac ad"

launch() {
  for p in $TRAIN; do
    f="train.tgz.part-$p"
    [ -f "$f" ] && [ ! -f "$f.aria2" ] && continue
    setsid aria2c -x16 -s16 -k16M --file-allocation=none --retry-wait=5 --max-tries=0 \
      --auto-file-renaming=false --console-log-level=error --summary-interval=600 \
      -d "$DEST" -o "$f" "$BASE/train/$f" >> "$DEST/train-$p.log" 2>&1 &
    sleep 0.4
  done
  for p in $VAL; do
    f="val.tgz.part-$p"
    [ -f "$f" ] && [ ! -f "$f.aria2" ] && continue
    setsid aria2c -x16 -s16 -k16M --file-allocation=none --retry-wait=5 --max-tries=0 \
      --auto-file-renaming=false --console-log-level=error --summary-interval=600 \
      -d "$DEST" -o "$f" "$BASE/val/$f" >> "$DEST/val-$p.log" 2>&1 &
    sleep 0.4
  done
}

killall_aria() {
  for pid in $(ps -eo pid,cmd | grep "[a]ria2c" | awk '{print $1}'); do
    kill -9 "$pid" 2>/dev/null
  done
}

ROUND=0
while [ $ROUND -lt 80 ]; do
  ROUND=$((ROUND+1))
  LEFT=$(ls "$DEST"/*.aria2 2>/dev/null | wc -l)
  if [ "$LEFT" -eq 0 ]; then
    log "无未完成分片，退出"
    break
  fi
  log "--- 第 $ROUND 轮，未完成 $LEFT 片 ---"
  launch
  sleep 1200
  killall_aria
  sleep 5
  B=$(du -cB1 "$DEST"/*.part-* 2>/dev/null | tail -1 | cut -f1)
  log "第 $ROUND 轮结束：$(( ${B:-0}/1000000000 )) GB，未完成 $(ls "$DEST"/*.aria2 2>/dev/null | wc -l) 片"

  # 连续 3 轮没有增长 → 异常，写标记
  if [ -n "$PREV" ] && [ "${B:-0}" -le "$PREV" ]; then
    NOGROW=$(( ${NOGROW:-0} + 1 ))
  else
    NOGROW=0
  fi
  PREV=${B:-0}
  if [ "$NOGROW" -ge 3 ]; then
    log "!! 连续 3 轮无增长，停在 $(( ${B:-0}/1000000000 )) GB，守护退出待查"
    break
  fi
done

B=$(du -cB1 "$DEST"/*.part-* 2>/dev/null | tail -1 | cut -f1)
C=$(ls "$DEST"/*.aria2 2>/dev/null | wc -l)
log "=== 守护结束：$(( ${B:-0}/1000000000 )) GB，未完成 $C 片 ==="
rm -f "$PIDF"
