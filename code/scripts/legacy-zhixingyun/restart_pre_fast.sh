#!/bin/bash
# 重启三路预训练：关键是给每个进程限单线程，消除 240 线程抢 16 核的上下文切换风暴
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
cd /root/code
source /root/venv/bin/activate
for f in vehicle rsu drone; do
  setsid nohup env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    python -m opencood.tools.train \
    --hypes_yaml opencood/hypes_yaml/airv2x/lidar/det/airv2x_heal/single/airv2x_HEAL_${f}_lidar.yaml \
    --worker 4 > /root/ckpt/pre_${f}.log 2>&1 < /dev/null &
  sleep 40
done
echo started
