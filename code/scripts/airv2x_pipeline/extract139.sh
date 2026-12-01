#!/bin/bash
# 等全集评测跑完 → 重新解压 val 4 个分片（跳过 camera/depth png）→ 记录结果
# 触发：研究者 2026-11-29 同意补 139 帧；补完自动关机保盘（关机由本机侧执行）
set -u
LOG=/root/extract139.log
RAW=/root/autodl-fs/val_raw
OUT=/root/airv2x/val
echo "==== WAIT $(date '+%F %T') 等 full_set.py 退出" >> $LOG
while pgrep -f full_set.py > /dev/null; do sleep 60; done
echo "==== START $(date '+%F %T')" >> $LOG
df -h $OUT | tail -1 >> $LOG
ls -d $OUT/*/timestamp_* | wc -l >> $LOG
pigz -dc $RAW/val.tgz.part-aa $RAW/val.tgz.part-ab $RAW/val.tgz.part-ac $RAW/val.tgz.part-ad 2>/dev/null \
  | tar -x -C $OUT --exclude='*_camera.png' --exclude='*_depth.png'
RC=$?
echo "==== DONE $(date '+%F %T') rc=$RC" >> $LOG
ls -d $OUT/*/timestamp_* | wc -l >> $LOG
find $OUT -name '*.pcd' | wc -l >> $LOG
df -h $OUT | tail -1 >> $LOG
