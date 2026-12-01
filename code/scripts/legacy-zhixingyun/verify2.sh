#!/bin/bash
# 用 pigz 多线程做完整性校验（gzip 单线程只有 60 MB/s，pigz 8 线程可到 300+ MB/s）
# 十二个分片是同一个 tar.gz 的字节切片，必须按顺序拼接成一个流再校验。
D=/mnt/data/airv2x_raw
R=/root/verify2_result.txt
cd "$D" || exit 1
: > "$R"

TRAIN="train.tgz.part-aa train.tgz.part-ab train.tgz.part-ac train.tgz.part-ad train.tgz.part-ae train.tgz.part-af train.tgz.part-ag train.tgz.part-ah"
VAL="val.tgz.part-aa val.tgz.part-ab val.tgz.part-ac val.tgz.part-ad"

log() { echo "$(date '+%F %T') $*" >> "$R"; }

log "START pigz 校验"
if cat $TRAIN | pigz -t -p 8 2>/dev/null; then log "GZIP train OK"; else log "GZIP train FAIL"; fi
if cat $VAL   | pigz -t -p 8 2>/dev/null; then log "GZIP val OK";   else log "GZIP val FAIL"; fi
log "DONE"
