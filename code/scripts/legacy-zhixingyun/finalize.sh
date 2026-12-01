#!/bin/bash
# 下载完成后自动收尾：等全部分片完成 → 精确校验大小 → 拼接后验 gzip → 写结果
D=/mnt/data/airv2x_raw
R=/root/finalize_result.txt
cd "$D" || exit 1
: > "$R"

SIZES="train.tgz.part-aa:32212254720 train.tgz.part-ab:32212254720 train.tgz.part-ac:32212254720 train.tgz.part-ad:32212254720 train.tgz.part-ae:32212254720 train.tgz.part-af:32212254720 train.tgz.part-ag:32212254720 train.tgz.part-ah:4643799159 val.tgz.part-aa:32212254720 val.tgz.part-ab:32212254720 val.tgz.part-ac:32212254720 val.tgz.part-ad:20729622156"

# 1. 等下载彻底结束（无 aria2 进程 且 无 .aria2 控制文件）
for i in $(seq 1 240); do
  A=$(ps -eo cmd | grep -c "[a]ria2c")
  C=$(ls "$D"/*.aria2 2>/dev/null | wc -l)
  if [ "$A" -eq 0 ] && [ "$C" -eq 0 ]; then break; fi
  sleep 60
done
echo "DOWNLOAD_END $(date '+%F %T') aria2=$(ps -eo cmd|grep -c '[a]ria2c') ctrl=$(ls $D/*.aria2 2>/dev/null|wc -l)" >> "$R"

# 2. 精确校验每个分片字节数
BAD=0
for item in $SIZES; do
  f="${item%%:*}"; e="${item##*:}"
  if [ ! -f "$f" ]; then echo "MISSING $f" >> "$R"; BAD=$((BAD+1)); continue; fi
  a=$(stat -c%s "$f")
  if [ "$a" -eq "$e" ]; then echo "OK $f $a" >> "$R"
  else echo "SIZE_BAD $f got=$a want=$e" >> "$R"; BAD=$((BAD+1)); fi
done
echo "SIZE_CHECK bad=$BAD" >> "$R"

# 3. 拼接后整体验 gzip（分片是同一 tar.gz 的字节切片，单段校验必然失败）
if [ "$BAD" -eq 0 ]; then
  echo "VERIFY_START $(date '+%F %T')" >> "$R"
  if cat train.tgz.part-aa train.tgz.part-ab train.tgz.part-ac train.tgz.part-ad \
         train.tgz.part-ae train.tgz.part-af train.tgz.part-ag train.tgz.part-ah \
       | gzip -t 2>/dev/null; then echo "GZIP train OK" >> "$R"; else echo "GZIP train FAIL" >> "$R"; fi
  if cat val.tgz.part-aa val.tgz.part-ab val.tgz.part-ac val.tgz.part-ad \
       | gzip -t 2>/dev/null; then echo "GZIP val OK" >> "$R"; else echo "GZIP val FAIL" >> "$R"; fi
fi

echo "FINALIZE_DONE $(date '+%F %T')" >> "$R"
