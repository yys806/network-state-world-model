#!/bin/bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd /root/code
: > /root/ckpt/sweep300.log
for pol in rand:0.3 l2:0.3 rand:0.1 l2:0.1; do
  echo "### POLICY $pol" >> /root/ckpt/sweep300.log
  /root/venv/bin/python -u /root/eval_v2xvit_blocks.py --policy "$pol" --frames 300 2>&1 \
    | grep -E 'RESULT|保留块|预测框' >> /root/ckpt/sweep300.log
done
echo "SWEEP_DONE" >> /root/ckpt/sweep300.log
