#!/bin/bash
# AirV2X 下载守护 v6 —— 轮流换连接，做到不掉速
#
# 原理（实测）：单条连接/单个 URL 会老化，新连接 8~9 MB/s，90 秒 5 MB/s，再 90 秒 2 MB/s。
# 若等掉速再「全部停掉重开」，每次有 ~20 秒完全不下，平均只有 6 MB/s。
# 改成：每 25 秒只把最老的那个 aria2 换掉，其余 9 个照常下载，
# 总量不出现空档，同时每条连接的年龄都被压在阈值内。
#
# 兜底：若整体速度仍连续低于 3 MB/s，则全量重启一次。
DEST="/mnt/data/airv2x_raw"
BASE="https://hf-mirror.com/datasets/xiangbog/AirV2X-Perception/resolve/main"
PIDF=/root/dl_v6.pid
SPEEDLOG=/root/dl_speed.log
MAINLOG=/root/dl_v6.log
cd "$DEST" || exit 1

if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then
  echo "已在运行 pid=$(cat "$PIDF")"; exit 0
fi
echo $$ > "$PIDF"
echo "[$(date '+%F %T')] v6 启动 pid=$$" >> "$MAINLOG"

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

running_for() {    # $1=分片文件名，判断是否已有进程在跑
  ps -eo cmd | grep -q "[a]ria2c .*-o $1 "   # [a] 防 grep 自匹配
}

launch_missing() {
  for p in $TRAIN; do
    f="train.tgz.part-$p"
    [ -f "$f" ] && [ ! -f "$f.aria2" ] && continue
    running_for "$f" || { echo "[$(date '+%F %T')] 补启 $f" >> "$MAINLOG"; launch_one train "$p"; }
  done
  for p in $VAL; do
    f="val.tgz.part-$p"
    [ -f "$f" ] && [ ! -f "$f.aria2" ] && continue
    running_for "$f" || { echo "[$(date '+%F %T')] 补启 $f" >> "$MAINLOG"; launch_one val "$p"; }
  done
}

kill_all() {
  for pid in $(ps -eo pid,cmd | grep "[a]ria2c" | awk '{print $1}'); do kill -TERM "$pid" 2>/dev/null; done
  sleep 6
  for pid in $(ps -eo pid,cmd | grep "[a]ria2c" | awk '{print $1}'); do kill -9 "$pid" 2>/dev/null; done
  sleep 2
}

cur_bytes() { du -cB1 "$DEST"/*.part-* 2>/dev/null | tail -1 | cut -f1; }
pending()   { ls "$DEST"/*.aria2 2>/dev/null | wc -l; }

# 清场，确保进程数 = 待下文件数
kill_all
PREV=$(cur_bytes); PREV=${PREV:-0}
launch_missing
sleep 15
echo "[$(date '+%F %T')] 启动完成：aria2=$(ps -eo pid,cmd|grep -c '[a]ria2c') 待下=$(pending)" >> "$MAINLOG"

TICK=0
LOW=0
PREV_T=$(date +%s)
while : ; do
  sleep 25
  TICK=$((TICK+1))

  P=$(pending)
  if [ "$P" -eq 0 ]; then
    echo "[$(date '+%F %T')] 全部分片完成" >> "$MAINLOG"
    break
  fi

  # 轮流换掉最老的连接
  OLD=$(ps -eo pid,etimes,cmd | grep "[a]ria2c" | sort -k2 -rn | head -1 | awk '{print $1}')
  if [ -n "$OLD" ]; then
    kill -TERM "$OLD" 2>/dev/null
  fi
  sleep 1
  launch_missing

  # 每 90 秒记录一次真实速度
  if [ $((TICK % 4)) -eq 0 ]; then
    NOW=$(cur_bytes); NOW=${NOW:-0}
    T=$(date +%s)
    DT=$(( T - PREV_T )); [ "$DT" -lt 1 ] && DT=1
    SPD=$(( (NOW - PREV) / DT / 1000000 ))
    echo "$(date '+%F %T') ${SPD} ${NOW} ${P} $(ps -eo pid,cmd|grep -c '[a]ria2c')" >> "$SPEEDLOG"
    PREV=$NOW; PREV_T=$T
    if [ "$SPD" -lt 3 ]; then LOW=$((LOW+1)); else LOW=0; fi
    if [ "$LOW" -ge 3 ]; then
      echo "[$(date '+%F %T')] 整体掉到 ${SPD}MB/s 连续 3 次，全量重启" >> "$MAINLOG"
      kill_all
      launch_missing
      LOW=0
      sleep 15
      PREV=$(cur_bytes); PREV=${PREV:-0}
    fi
  fi
done

kill_all
NOW=$(cur_bytes)
echo "[$(date '+%F %T')] v6 结束，总计 $(( ${NOW:-0}/1000000000 )) GB" >> "$MAINLOG"
rm -f "$PIDF"