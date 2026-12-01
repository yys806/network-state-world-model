#!/bin/bash
# PIJWM AirV2X 选择性解压：跳过 camera/depth 的 png，保留 pcd/metadata/map
# 依据：单场景实测 png 占 82.27%（camera 49.4% + depth 28.8%），map 仅 0.28%
# map_*.png 是分割标签，代码 _wrap_segmentation_map 会读，必须保留
set -u -o pipefail
RAW=/mnt/data/airv2x_raw
OUT=/mnt/data/airv2x
LOG=/mnt/data/extract.log
mkdir -p "$OUT"

echo "===== START $(date '+%F %T')" >> "$LOG"

extract_split () {
  local name="$1"
  local nsplit="$2"
  local parts=()
  local i letter
  for i in $(seq 0 $((nsplit-1))); do
    letter=$(printf "\\$(printf '%03o' $((97+i)))")
    parts+=("$RAW/${name}.tgz.part-a${letter}")
  done
  echo "----- $name 分片数 ${#parts[@]}" >> "$LOG"

  # 12 片是同一条 gzip 流的字节切片，必须按序 cat 拼接后整体解压
  if cat "${parts[@]}" | pigz -dc -p 4 | tar -x -C "$OUT" \
        --exclude='*_camera.png' --exclude='*_depth.png'; then
    echo "[OK] $name 完成 $(date '+%F %T')" >> "$LOG"
  else
    echo "[FAIL] $name rc=$? $(date '+%F %T')" >> "$LOG"
  fi
}

# train(8片) 与 val(4片) 两条流并行，各 4 线程
extract_split train 8 &
P1=$!
extract_split val 4 &
P2=$!
wait $P1; R1=$?
wait $P2; R2=$?

echo "===== 解压结束 train_rc=$R1 val_rc=$R2 $(date '+%F %T')" >> "$LOG"
du -sh "$OUT"/train "$OUT"/val 2>/dev/null >> "$LOG"
df -h /mnt/data >> "$LOG"
echo "ALL_DONE" >> "$LOG"
