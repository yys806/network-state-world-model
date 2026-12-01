#!/bin/bash
# PIJWM AirV2X 选择性解压：只跳过 camera/depth 的 png，保留 pcd/metadata/map
# 用途：纯 LiDAR 训练不需要相机与深度图（占 78% 字节），地图 png 必须保留（分割标签）
set -u
RAW=/mnt/data/airv2x_raw
OUT=/mnt/data/airv2x
LOG=/mnt/data/extract.log
mkdir -p "$OUT"

echo "===== START $(date '+%F %T')" >> "$LOG"

extract_split () {
  local name="$1"          # train | val
  local nsplit="$2"        # 分片数
  local parts=()
  local i
  for i in $(seq 0 $((nsplit-1))); do
    local letter=$(printf "\\$(printf '%03o' $((97+i)))")
    parts+=("$RAW/${name}.tgz.part-a${letter}")
  done
  echo "----- $name 分片数 ${#parts[@]}" >> "$LOG"

  # 12 片是同一条 gzip 流的字节切片，必须按序 cat 拼接后整体解压
  cat "${parts[@]}" \
    | gzip -dc \
    | tar -x -C "$OUT" \
        --exclude='*_camera.png' \
        --exclude='*_depth.png' \
    && echo "[OK] $name 解压完成 $(date '+%F %T')" >> "$LOG" \
    || echo "[FAIL] $name 解压失败 rc=$? $(date '+%F %T')" >> "$LOG"
}

# train 8 片、val 4 片；两条流串行跑，避免 CPU 争抢
extract_split train 8
extract_split val 4

echo "===== DONE $(date '+%F %T')" >> "$LOG"
du -sh "$OUT"/* 2>/dev/null >> "$LOG"
echo "ALL_DONE" >> "$LOG"
