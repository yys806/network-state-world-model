# -*- coding: utf-8 -*-
"""用官方 eval_utils 对同一份已保存预测框算 AP（纯 CPU）"""
import pickle, sys, os, tempfile
import numpy as np
import torch

sys.path.insert(0, "/home/ubuntu/code"); sys.path.insert(0, "/home/ubuntu")
import opencood.utils.eval_utils as eval_utils

raws = pickle.load(open("/home/ubuntu/lg100.pkl", "rb"))
arms = sorted({r["arm"] for r in raws})

def init():
    return {th: {"tp": [], "fp": [], "gt": 0, "score": []} for th in (0.3, 0.5, 0.7)}

for arm in arms:
    sel = [r for r in raws if r["arm"] == arm]
    stat = init()
    for r in sel:
        bx = np.asarray(r["box"], dtype=float).reshape(-1, 8, 3)
        sc = np.asarray(r["score"], dtype=float).reshape(-1)
        gt = np.asarray(r["gt"], dtype=float).reshape(-1, 8, 3)
        eval_utils.caluclate_tp_fp(torch.from_numpy(bx), torch.from_numpy(sc),
                                   torch.from_numpy(gt), stat, 0.5)
    tmp = tempfile.mkdtemp()
    try:
        res = eval_utils.eval_final_results(stat, tmp)
    except Exception as e:
        print(f"{arm}: 官方评测报错 {type(e).__name__}: {e}")
        continue
    vals = list(res) if isinstance(res, (tuple, list)) else [res]
    aps = [v for v in vals if isinstance(v, (int, float))]
    ap50 = aps[1] if len(aps) >= 3 else (aps[0] if aps else float("nan"))
    scale = 1.0 if ap50 > 1.0 else 100.0
    print(f"{arm}: 官方 eval_utils AP@0.5 = {ap50*scale:.2f}  (返回 {len(aps)} 个标量)")
