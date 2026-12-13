"""S5′-pre 结果分析：把两段的 U(S,z) 拼成格点，检查拐点，并按预注册验一次规则。

用法：python analyze_s5_grid.py <0-199.json> <200-399.json>
"""
import json
import sys

import numpy as np

ARMS = {
    "d0": (0,), "row4_off": (4,), "row5_off": (5,),
    "row4_d1": (4,), "row4_d2": (4,),
    "row5_d1": (5,), "row5_d2": (5,),
    "both_d1": (4, 5), "both_d2": (4, 5),
}


def load(p):
    d = json.load(open(p, encoding="utf-8"))
    return {k: v.get("AP50", 0.0) for k, v in d["arms"].items()}, d.get("frames", [])


def main():
    a, fa = load(sys.argv[1])
    b, fb = load(sys.argv[2])
    print(f"定参段 {sys.argv[1]}  帧 {len(fa)}")
    print(f"测试段 {sys.argv[2]}  帧 {len(fb)}")

    print("\n=== U(S,z) 格点 ===")
    hdr = f"{'arm':<12}{'dev':>8}{'test':>8}{'Δ(test-dev)':>14}"
    print(hdr)
    for k in sorted(a):
        if k in b:
            print(f"{k:<12}{a[k]:>8.2f}{b[k]:>8.2f}{b[k]-a[k]:>14.2f}")

    print("\n=== 判死对照 ===")
    for seg, d in (("dev", a), ("test", b)):
        if "d0" in d and "self_replace" in d:
            print(f"  {seg}: self_replace - d0 = {d['self_replace'] - d['d0']:+.3f}")

    print("\n=== 拐点检查（该源过期是否不如直接丢） ===")
    for seg, d in (("dev", a), ("test", b)):
        print(f"  [{seg}]")
        for src, off, d1, d2 in (("路侧(row4)", "row4_off", "row4_d1", "row4_d2"),
                                 ("无人机(row5)", "row5_off", "row5_d1", "row5_d2")):
            if off in d and d1 in d:
                v1 = d.get(d1, float("nan"))
                v2 = d.get(d2, float("nan"))
                print(f"    {src}: 直接丢={d[off]:.2f}  z=1={v1:.2f}  z=2={v2:.2f}"
                      f"  → z=1{'优于' if v1 > d[off] else '不如'}直接丢"
                      f"，z=2{'优于' if v2 > d[off] else '不如'}直接丢")

    print("\n=== 预注册规则在测试段的表现（零参数） ===")
    if "d0" in b:
        base = b["d0"]
        best = max((v, k) for k, v in b.items() if k in ARMS)
        print(f"  基线 d0 = {base:.2f}")
        print(f"  测试段最优实测臂 = {best[1]} {best[0]:.2f}（+{best[0]-base:.2f}）")
        print("  注：规则必须在 dev 段定，不能直接取 test 最优——这里只作上限参考")


if __name__ == "__main__":
    main()
