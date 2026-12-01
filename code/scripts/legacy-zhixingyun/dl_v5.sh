#!/bin/bash
# AirV2X 下载守护 v5 —— 主动保速
#   · 每 90 秒实测一次下载速度，写入 /root/dl_speed.log
#   · 速度连续 2 次低于 4.0 MB/s → 立刻重开 aria2（重新领签名，破解 403 掉速）
#   · 有 .aria2 控制文件但没有对应进程 → 单独补启
#   · 杀进程用 TERM 先礼后兵，保证控制文件完整、不丢进度
DEST="/mnt/data/airv2x_raw"
BASE="https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
PIDF=/root/dl_v5.pid
SPEEDLOG=/root/dl_speed.log
MAINLOG=/root/dl_v5.log
THRESH=7            # MB/s（必须是整数，bash 比较不认小数） 掉速阈值（实测：新连接 8，90 秒后 5，再 90 秒 2）
SAMPLES=1           # 一转慢就换连接，越早换越接近峰值
cd "$DEST" || exit 1

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "已在运行 pid=$(cat "$PIDF")"; exit 0
fi
echo $$ > "$PIDF"
echo "[$(date '+%F %T')] v5 启动 pid=$$" >> "$MAINLOG"

TRAIN="aa ab ac ad ae af ag ah"
VAL="aa ab ac ad"

launch_one() {
  local dir="$1" p="$2"
  local f="$dir.tgz.part-$p"
  setsid aria2c -x16 -s16 -k16M --file-allocation=none --retry-wait=5 --max-tries=0 \
    --auto-file-renaming=false --console-log-level=error --summary-interval=600 \
    -d "$DEST" -o "$f" "$BASE/$dir/$f" >> "$DEST/$dir-$p.log" 2>&1 &
  sleep 0.3
}

launch_all() {
  for p in $TRAIN; do
    f="train.tgz.part-$p"
    [ -f "$f" ] && [ ! -f "$f.aria2" ] && continue
    launch_one train "$p"
  done
  for p in $VAL; do
    f="val.tgz.part-$p"
    [ -f "$f" ] && [ ! -f "$f.aria2" ] && continue
    launch_one val "$p"
  done
}

stop_all() {
  for pid in $(ps -eo pid,cmd | grep "[a]ria2c" | awk '{print $1}'); do
    kill -TERM "$pid" 2>/dev/null
  done
  sleep 5
  for pid in $(ps -eo pid,cmd | grep "[a]ria2c" | awk '{print $1}'); do
    kill -9 "$pid" 2>/dev/null
  done
  sleep 2
}

cur_bytes() { du -cB1 "$DEST"/*.part-* 2>/dev/null | tail -1 | cut -f1; }
pending()   { ls "$DEST"/*.aria2 2>/dev/null | wc -l; }

launch_all
PREV=$(cur_bytes); PREV=${PREV:-0}
LOW=0
CYCLE=0

while : ; do
  sleep 90
  NOW=$(cur_bytes); NOW=${NOW:-0}
  DELTA=$(( (NOW - PREV) / 1000000 ))
  SPD=$(( DELTA / 90 ))     # 近似 MB/s（90 秒窗口）
  CYCLE=$((CYCLE+1))
  P=$(pending)
  N=$(ps -eo pid,cmd | grep -c "[a]ria2c")
  echo "$(date '+%F %T') ${SPD} ${NOW} ${P} ${N}" >> "$SPEEDLOG"

  if [ "$P" -eq 0 ]; then
    echo "[$(date '+%F %T')] 全部分片完成，总 $(( NOW/1000000000 )) GB" >> "$MAINLOG"
    break
  fi

  # 补启：有控制文件却没有进程
  if [ "$N" -lt "$P" ]; then
    echo "[$(date '+%F %T')] 进程 $N < 待下 $P，补启" >> "$MAINLOG"
    launch_all
  fi

  # 掉速自愈
  if [ "$SPD" -lt "$THRESH" ]; then
    LOW=$((LOW+1))
  else
    LOW=0
  fi
  if [ "$LOW" -ge "$SAMPLES" ]; then
    echo "[$(date '+%F %T')] 掉速 ${SPD}MB/s 连续 ${LOW} 次(<${THRESH})，重启全部 aria2 重领签名" >> "$MAINLOG"
    stop_all
    launch_all
    LOW=0
    sleep 20
    PREV=$(cur_bytes); PREV=${PREV:-0}
    continue
  fi

  # 每 20 分钟例行换一次签名（预防性）
  if [ $((CYCLE % 20)) -eq 0 ]; then
    echo "[$(date '+%F %T')] 例行换签名（速度 ${SPD}MB/s）" >> "$MAINLOG"
    stop_all
    launch_all
    LOW=0
    sleep 20
    PREV=$(cur_bytes); PREV=${PREV:-0}
    continue
  fi

  PREV=$NOW
done

stop_all
NOW=$(cur_bytes)
echo "[$(date '+%F %T')] v5 结束，总计 $(( ${NOW:-0}/1000000000 )) GB" >> "$MAINLOG"
rm -f "$PIDF"