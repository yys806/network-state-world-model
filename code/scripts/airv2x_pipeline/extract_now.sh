#!/bin/bash
set -u
LOG=/root/extract139.log
RAW=/root/autodl-fs/val_raw
OUT=/root/airv2x/val
echo "==== START $(date '+%F %T') 直接解压（无等待循环）" >> $LOG
ls -d $OUT/*/timestamp_* | wc -l >> $LOG
pigz -dc $RAW/val.tgz.part-aa $RAW/val.tgz.part-ab $RAW/val.tgz.part-ac $RAW/val.tgz.part-ad 2>/dev/null \
  | tar -x -C $OUT --exclude='*_camera.png' --exclude='*_depth.png'
RC=$?
echo "==== DONE $(date '+%F %T') rc=$RC" >> $LOG
ls -d $OUT/*/timestamp_* | wc -l >> $LOG
find $OUT -name '*.pcd' | wc -l >> $LOG
df -h $OUT | tail -1 >> $LOG
