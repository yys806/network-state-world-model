#!/bin/bash
source /root/venv/bin/activate
cd /root
python eval_official.py --cfg /root/code/opencood/logs/airv2x_HEAL_collab_lidar/default__2026_11_27_13_01_03/config.yaml --ckpt /root/code/opencood/logs/airv2x_HEAL_collab_lidar/default__2026_11_27_13_01_03/net_epoch13.pth > /root/ckpt/eval_heal13.log 2>&1
echo EVAL_DONE >> /root/ckpt/eval_heal13.log
cd /root/code
setsid nohup python -m opencood.tools.train --hypes_yaml x --model_dir /root/code/opencood/logs/airv2x_HEAL_collab_lidar/default__2026_11_27_13_01_03 --worker 6 > /root/ckpt/heal_fix3.log 2>&1 < /dev/null &
