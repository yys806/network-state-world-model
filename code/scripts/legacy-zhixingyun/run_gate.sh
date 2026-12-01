#!/bin/bash
cd /root/code
for ET in vehicle rsu; do
  echo "########## ego=$ET ##########"
  OMP_NUM_THREADS=1 /root/venv/bin/python -u /root/ego_gate.py --ego $ET --frames 24 --stride 50 --policies full,l2:0.3 --out /root/ckpt/egogate_$ET.json 2>&1 | grep -viE 'warning|warn|EmptyPoint|grid_size|model_lib|target_model|Loading|Dataset dir|max cav|proj_first|correct_lidar|patched'
done
echo ALL_DONE
