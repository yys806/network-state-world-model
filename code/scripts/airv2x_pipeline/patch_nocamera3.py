#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""补丁 3：无相机模式下 `torch.stack(imgs)` 等 7 个 stack 的空列表保护。

确认过 `opencood/models/airv2x_v2xvit.py` 里**没有任何 imgs/camera 引用**，
即该检测器是纯 LiDAR 的，`cam_inputs` 算出来但从不消费。因此空列表给空张量是安全的。

做法：在 cam_inputs 那段里，把 `torch.stack(x)` 统一换成 `_safe_stack(x, shape)`。
不动别的代码，不用正则改全文，只改 `"cam_inputs":` 之后 12 行内出现的 7 处。
"""
import io
import sys

PATH = "/root/code/opencood/data_utils/datasets/airv2x/intermediate_fusion_dataset.py"
MARK = "# [PIJWM-PATCH] safe_stack"

src = io.open(PATH, encoding="utf-8").read()
if MARK in src:
    print("已经打过补丁 3，跳过")
    sys.exit(0)

# 1) 插入 _safe_stack 辅助函数（放在第一个 import 之后的位置：文件末尾之前不行，要在使用前定义）
helper = '''

# [PIJWM-PATCH] safe_stack：空列表返回空张量，供无相机模式使用
def _safe_stack(lst, shape):
    if len(lst) == 0:
        return torch.zeros(*shape)
    return torch.stack(lst)

'''
# 插到 class 定义之前
idx = src.find("\nclass ")
if idx < 0:
    print("[FATAL] 找不到 class 定义，无法插入辅助函数")
    sys.exit(1)
src = src[:idx] + helper + src[idx:]

# 2) 在 cam_inputs 段落里替换 7 个 stack
anchor = '"cam_inputs":'
pos = src.find(anchor)
if pos < 0:
    print("[FATAL] 找不到 cam_inputs 段")
    sys.exit(1)
head, tail = src[:pos], src[pos:]
end = tail.find("}\n            }\n        )")
if end < 0:
    # 退化：取后续 900 字符
    end = 900
block = tail[:end]
repl = [
    ("torch.stack(imgs)", "_safe_stack(imgs, (0, 3, 1, 1))"),
    ("torch.stack(intrins)", "_safe_stack(intrins, (0, 3, 3))"),
    ("torch.stack(extrinsics)", "_safe_stack(extrinsics, (0, 4, 4))"),
    ("torch.stack(rots)", "_safe_stack(rots, (0, 3, 3))"),
    ("torch.stack(trans)", "_safe_stack(trans, (0, 3))"),
    ("torch.stack(post_rots)", "_safe_stack(post_rots, (0, 3, 3))"),
    ("torch.stack(post_trans)", "_safe_stack(post_trans, (0, 3))"),
]
n = 0
for a, b in repl:
    if a in block:
        block = block.replace(a, b)
        n += 1
src = head + block + tail[end:]

io.open(PATH, "w", encoding="utf-8").write(src)
print(f"补丁 3 已应用：插入 _safe_stack，替换 {n}/7 处 stack")