#!/bin/bash
# PIJWM 2.1.13：质量曲线全量确认（1223 帧 × 8 个保留比例）
# 目的：GPT 裁决「40% 峰值得花约 ¥3 在全量上确认」，本脚本执行该确认。
# 用 nohup 脱离 SSH 会话，断线不中断。
cd /root/code || exit 1
LOG=/root/ckpt/qfull.log
rm -f /root/ckpt/qfull.json /root/ckpt/qfull_pf.json
nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  /root/venv/bin/python -u /root/eval_blocks_v2.py \
  --policies 'l2:0.05,l2:0.1,l2:0.2,l2:0.3,l2:0.5,l2:0.7,l2:0.9,full' \
  --frames 0 --workers 8 \
  --out /root/ckpt/qfull.json --dump-per-frame /root/ckpt/qfull_pf.json \
  > "$LOG" 2>&1 &
echo "STARTED pid=$!"
