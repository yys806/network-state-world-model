#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""纯 numpy 的 GBDT 推理（云端用，不依赖 sklearn/scipy）。

用法：
    from proxy_np import Proxy
    p = Proxy("ckpt/proxy_mdelta.json")
    y = p.predict(X)      # X: (n, 27) float
"""
import json

import numpy as np


class Proxy:
    def __init__(self, path):
        d = json.load(open(path, encoding="utf-8"))
        self.features = d["features"]
        self.lr = float(d["learning_rate"])
        self.init = float(d["init"])
        self.trees = d["trees"]
        self.n_feat = len(self.features)

    def _one(self, x, t):
        left, right, feat, thr, val = t["left"], t["right"], t["feat"], t["thr"], t["val"]
        i = 0
        while left[i] != -1:
            i = left[i] if x[feat[i]] <= thr[i] else right[i]
        return val[i]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        assert X.shape[1] == self.n_feat, f"特征数不符：{X.shape[1]} vs {self.n_feat}"
        out = np.full(X.shape[0], self.init, dtype=float)
        for t in self.trees:
            for j in range(X.shape[0]):
                out[j] += self.lr * self._one(X[j], t)
        return out


if __name__ == "__main__":
    import sys
    p = Proxy(sys.argv[1] if len(sys.argv) > 1 else "ckpt/proxy_mdelta.json")
    print("树数", len(p.trees), "特征", p.n_feat)
