#!/bin/bash
# 训练看护：每 3 分钟检查一次，发现异常就记录；GPU 利用率连续低于 60% 就记录告警
LOG=/root/ckpt/watch_loop.log
while true; do
  TS=$(date '+%H:%M:%S')
  UTIL=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
  MEM=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  NTR=$(pgrep -cf 'opencood.tools.train' || echo 0)
  LOAD=$(cut -d' ' -f1 /proc/loadavg)
  V=$(tail -c 400 /root/ckpt/pre_vehicle.log 2>/dev/null | tr '\r' '\n' | grep -aoE 'epoch [0-9]+]\[[0-9]+/[0-9]+\]' | tail -1)
  R=$(tail -c 400 /root/ckpt/pre_rsu.log 2>/dev/null | tr '\r' '\n' | grep -aoE 'epoch [0-9]+]\[[0-9]+/[0-9]+\]' | tail -1)
  D=$(tail -c 400 /root/ckpt/pre_drone.log 2>/dev/null | tr '\r' '\n' | grep -aoE 'epoch [0-9]+]\[[0-9]+/[0-9]+\]' | tail -1)
  C=$(tail -c 400 /root/ckpt/collab.log 2>/dev/null | tr '\r' '\n' | grep -aoE 'epoch [0-9]+]\[[0-9]+/[0-9]+\]|Validation Loss = [0-9.]+' | tail -1)
  echo "$TS util=${UTIL}% mem=${MEM}MiB nproc=$NTR load=$LOAD | veh $V | rsu $R | drn $D | collab $C" >> $LOG
  sleep 180
done
