#!/bin/bash
# PIJWM 夜间流水线：等下载完 → 解压 → 校验 → 逐块字节探针 → 汇总
# 设计原则：每步幂等、每步落日志、失败立即停并留现场，绝不静默跳过。
set -u
LOG=/root/night.log
RAW=/root/autodl-fs/val_raw
DEST=/root/airv2x
CKPT=/root/ckpt
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

say "===== 夜间流水线启动 ====="

# ---------- 1. 等下载完（4 片都在且最后一片不再增长） ----------
say "阶段1：等下载完成"
prev=0; stable=0
for i in $(seq 1 720); do          # 最多等 6 小时
    n=$(ls "$RAW"/val.tgz.part-* 2>/dev/null | wc -l)
    sz=$(du -sb "$RAW" 2>/dev/null | awk '{print $1}')
    sz=${sz:-0}
    if [ "$n" -ge 4 ]; then
        if [ "$sz" -eq "$prev" ]; then stable=$((stable+1)); else stable=0; fi
        prev=$sz
        if [ "$stable" -ge 8 ]; then       # 连续 8 次(约 2 分钟)不变
            say "下载完成：$n 片，共 $((sz/1024/1024/1024)) GB"
            break
        fi
    fi
    if [ $((i % 10)) -eq 0 ]; then say "  等待中：$n 片 / $((sz/1024/1024/1024)) GB"; fi
    sleep 15
done
if [ "$(ls "$RAW"/val.tgz.part-* 2>/dev/null | wc -l)" -lt 4 ]; then
    say "[FATAL] 下载未完成，停止"; exit 1
fi

# ---------- 2. 解压（跳过相机与深度，省 85 GB） ----------
say "阶段2：解压到 $DEST（跳过 camera/depth）"
mkdir -p "$DEST"
df -h / | tail -1 | tee -a "$LOG"
cd "$RAW" || exit 1
cat val.tgz.part-aa val.tgz.part-ab val.tgz.part-ac val.tgz.part-ad \
  | pigz -dc -p 6 \
  | tar -x -C "$DEST" \
        --exclude='*_camera.png' \
        --exclude='*_depth.png' \
  2>>"$LOG"
rc=$?
say "解压返回码 $rc"
if [ $rc -ne 0 ]; then say "[FATAL] 解压失败"; exit 1; fi

# ---------- 3. 校验 ----------
say "阶段3：校验"
find "$DEST" -name 'lidar.pcd' 2>/dev/null | wc -l | tee -a "$LOG"
find "$DEST" -maxdepth 2 -type d 2>/dev/null | head -3 | tee -a "$LOG"
du -sh "$DEST" 2>/dev/null | tee -a "$LOG"
df -h / | tail -1 | tee -a "$LOG"
say "残留 camera/depth 文件数（应为 0）：$(find "$DEST" \( -name '*_camera.png' -o -name '*_depth.png' \) 2>/dev/null | wc -l)"

# ---------- 4. 逐块字节探针 ----------
TRAINDIR="$DEST/train"
[ -d "$TRAINDIR" ] || TRAINDIR="$DEST/val"      # 只下了 val，train 目录不存在时指向 val（test 模式用不到）
say "阶段4：逐块字节探针（连续 20 帧，含帧间残差）"
cd /root || exit 1
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -u /root/probe_bytes_v31.py \
    --cfg "$CKPT/v2xvit/config.yaml" \
    --ckpt "$CKPT/v2xvit/best.pth" \
    --val "$DEST/val" --train "$TRAINDIR" \
    --start 0 --frames 20 --cells 12,24 --budget 180000 \
    --out "$CKPT/probe_bytes3.json" \
    --dump "$CKPT/probe_bytes3_rows.jsonl" \
    2>&1 | grep -viE 'warning|warn|EmptyPoint|grid_size|model_lib|target_model|Loading|Dataset dir|max cav|proj_first|correct_lidar|patched|xavier' | tee -a "$LOG"

say "===== 夜间流水线结束 ====="
say "汇总：$CKPT/probe_bytes3.json"
say "逐块：$CKPT/probe_bytes3_rows.jsonl"
