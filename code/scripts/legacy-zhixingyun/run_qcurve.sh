#!/bin/bash
# PIJWM 质量曲线：8 个保留比例 × 100 帧等间隔
# 用 nohup 脱离 SSH 会话，断线不中断
cd /root/code || exit 1
LOG=/root/ckpt/qcurve.log
rm -f /root/ckpt/qcurve.json /root/ckpt/qcurve_pf.json
nohup env OMP_NUM_THREADS=1 /root/venv/bin/python -u /root/eval_blocks_v2.py \
  --policies 'l2:0.05,l2:0.1,l2:0.2,l2:0.3,l2:0.5,l2:0.7,l2:0.9,full' \
  --frames 100 --stride 12 --workers 8 \
  --out /root/ckpt/qcurve.json --dump-per-frame /root/ckpt/qcurve_pf.json \
  > "$LOG" 2>&1 &
echo "STARTED pid=$!"
