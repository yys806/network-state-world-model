#!/bin/bash
# 重启下载：改用 -k16M 大分片，避开小块开销；断点续传保留
BASE="https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
DEST="/mnt/data/airv2x_raw"
cd "$DEST" || exit 1
log() { echo "[$(date '+%F %T')] $*"; }

log "=== 杀掉旧进程（保留 .aria2 断点）==="
pkill -f "aria2c.*airv2x_raw" 2>/dev/null
sleep 5
log "剩余 aria2: $(ps aux | grep -c '[a]ria2c')"

# train 期望大小：前 7 片 32212254720，第 8 片不同
declare -A SZ
for p in aa ab ac ad ae af ag; do SZ[train-$p]=32212254720; done
SZ[train-ah]=4643799159   # 实测 Content-Length
for p in aa ab ac; do SZ[val-$p]=32212254720; done
SZ[val-ad]=20729622156    # 实测 Content-Length

start_one() {
  local split=$1 part=$2
  local f="$split.tgz.part-$part"
  # 已完成则跳过
  if [ -f "$f" ] && [ ! -f "$f.aria2" ]; then
    local real=$(stat -c%s "$f")
    local want=${SZ[$split-$part]:-0}
    if [ "$want" -gt 0 ] && [ "$real" -ge "$want" ]; then
      log "已完成 $f ($((real/1000000000))G)，跳过"; return
    fi
  fi
  aria2c -x16 -s16 -k16M --file-allocation=none --retry-wait=10 --max-tries=0 \
    --auto-file-renaming=false --console-log-level=warn --summary-interval=600 \
    -d "$DEST" -o "$f" "$BASE/$split/$f" >> "$DEST/$split-$part.log" 2>&1 &
  sleep 1
}

for p in aa ab ac ad ae af ag ah; do start_one train $p; done
for p in aa ab ac ad; do start_one val $p; done

log "已重启，等待"
wait
log "=== 全部结束 ==="
df -h /mnt/data | tail -1
