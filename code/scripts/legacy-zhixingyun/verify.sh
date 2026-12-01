#!/bin/bash
# 校验 AirV2X 分片完整性。
# 关键：train.tgz.part-aa..ah 是同一个 tar.gz 按字节切成的多段，
# 单独 gzip -t 每一段必然失败，必须 cat 按顺序拼接后整流过 gzip -t。
D=/mnt/data/airv2x_raw
R=/root/verify_result.txt
: > "$R"
cd "$D" || exit 1

TRAIN="train.tgz.part-aa train.tgz.part-ab train.tgz.part-ac train.tgz.part-ad train.tgz.part-ae train.tgz.part-af train.tgz.part-ag train.tgz.part-ah"
VAL="val.tgz.part-aa val.tgz.part-ab val.tgz.part-ac val.tgz.part-ad"

(
  if cat $TRAIN | gzip -t 2>/dev/null; then echo "train OK" >> "$R"; else echo "train FAIL" >> "$R"; fi
) &
TPID=$!
(
  if cat $VAL | gzip -t 2>/dev/null; then echo "val OK" >> "$R"; else echo "val FAIL" >> "$R"; fi
) &
VPID=$!

wait $TPID $VPID
echo "DONE" >> "$R"
