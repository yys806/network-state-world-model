#!/bin/bash
# 只杀 opencood.tools.train 的真实 PID，用 pgrep 精确匹配后 kill
PIDS=$(pgrep -f "python -m opencood.tools.train" | tr '\n' ' ')
echo "killing: $PIDS"
for p in $PIDS; do kill $p 2>/dev/null; done
sleep 15
echo "after kill: $(pgrep -cf 'opencood.tools.train')"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
