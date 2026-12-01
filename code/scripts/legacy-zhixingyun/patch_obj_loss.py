#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""修官方 obj 损失：把全图 bce.mean() 换成同文件已实现的 focal obj_loss_func，
并按正样本数归一化（与 cls 损失同口径），同时恢复 obj_loss 日志。

依据：point_pillar_loss_multiclass.py 第 160 行官方原话
`# TODO(YH): check obj loss, consider how to weight this`，
其后 161-166 行用 bce.mean() 对 8800 格全图取平均，正样本梯度被稀释约 1e3 倍；
同文件第 217 行的 focal 版 obj_loss_func 从未被调用；第 175 行把日志注释掉。
"""
from pathlib import Path

P = Path("/root/code/opencood/loss/point_pillar_loss_multiclass.py")
src = P.read_text(encoding="utf-8")

OLD = '''        # TODO(YH): check obj loss, consider how to weight this
        obj_preds_sigmoid = torch.sigmoid(obj_preds)
        bce = -(
            pos_mask * torch.log(obj_preds_sigmoid + 1e-6)
            + (1 - pos_mask) * torch.log(1 - obj_preds_sigmoid + 1e-6)
        )
        obj_loss = bce.mean()

        total_loss = reg_loss + conf_loss + obj_loss'''

NEW = '''        # PIJWM_FIX_OBJ: 官方用 bce.mean() 对整张 BEV 取平均，正样本梯度被稀释约 1e3 倍，
        # 导致 obj 分支 sigmoid 长期停在 0.1-0.2、后处理(obj_threshold=0.20)出不了框。
        # 改用同文件已实现的 focal obj_loss_func，并复用 cls_weights（已按正样本数归一）。
        obj_loss_src = self.obj_loss_func(
            obj_preds, pos_mask.float(), weights=cls_weights
        )
        obj_loss = obj_loss_src.sum() / obj_preds.shape[0]
        obj_loss *= self.cls_weight

        total_loss = reg_loss + conf_loss + obj_loss'''

if "PIJWM_FIX_OBJ" in src:
    print("已修过，跳过")
    raise SystemExit(0)

assert src.count(OLD) == 1, "锚点不唯一或已被改动"
src = src.replace(OLD, NEW, 1)

# 恢复 obj_loss 日志，方便盯 obj 量级
OLD_LOG = '''                # "obj_loss{}".format(prefix): obj_loss.item(),'''
NEW_LOG = '''                "obj_loss{}".format(prefix): obj_loss.item(),'''
if OLD_LOG in src:
    src = src.replace(OLD_LOG, NEW_LOG, 1)
    print("[OK] 日志已恢复")

P.write_text(src, encoding="utf-8")
print("[OK] obj 损失已改为 focal + 正样本归一")
