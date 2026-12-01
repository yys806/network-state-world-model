#!/bin/bash
# AirV2X 下载守护 v3：先集中下 train（下完即可开训），train 完再下 val。
# 每 20 分钟重启一轮 aria2，规避 hf-mirror 签名 URL 1 小时过期导致的 403。
BASE="https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
DEST="/mnt/data/airv2x_raw"
cd "$DEST" || exit 1
log() { echo "[$(date '+%F %T')] $*"; }

TRAIN="aa ab ac ad ae af ag ah"
VAL="aa ab ac ad"

run_set() {
  local dir="$1"; shift
  local list="$1"
  local round=0
  while [ $round -lt 60 ]; do
    round=$((round+1))
    local left=0
    for p in $list; do [ -f "$DEST/$dir.tgz.part-$p.aria2" ] && left=$((left+1)); done
    [ "$left" -eq 0 ] && { log "$dir 全部完成"; return 0; }
    log "=== $dir 第 $round 轮（未完成 $left 片）==="
    for p in $list; do
      f="$dir.tgz.part-$p"
      [ -f "$f" ] && [ ! -f "$f.aria2" ] && continue
      aria2c -x16 -s16 -k16M --file-allocation=none --retry-wait=5 --max-tries=0 \
        --auto-file-renaming=false --console-log-level=error --summary-interval=600 \
        -d "$DEST" -o "$f" "$BASE/$dir/$f" >> "$DEST/$dir-$p.log" 2>&1 &
      sleep 0.4
    done
    sleep 1200
    for p in $(ps -eo pid,cmd | grep "[a]ria2c" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done
    sleep 5
    local b=$(du -cB1 "$DEST/$dir".tgz.part-* 2>/dev/null | tail -1 | cut -f1)
    log "$dir 本轮结束，已下 $(( ${b:-0}/1000000000 )) GB"
  done
}

run_set train "$TRAIN"
run_set val   "$VAL"

log "=== 守护结束 ==="
for p in $(ps -eo pid,cmd | grep "[a]ria2c" | awk '{print $1}'); do kill -9 $p 2>/dev/null; done
sleep 3
b=$(du -cB1 "$DEST"/*.part-* 2>/dev/null | tail -1 | cut -f1)
c=$(ls "$DEST"/*.aria2 2>/dev/null | wc -l)
log "总计 $(( ${b:-0}/1000000000 )) GB，未完成 $c 片"
