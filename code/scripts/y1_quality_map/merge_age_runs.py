"""合并两段混龄生成产物（60k/120k + 20k/40k）为一个评估输入。

只做拼接与元数据登记，不改任何行内容；不满足基本一致性就报错退出。
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import json
import sys
from pathlib import Path

BASE = Path(str(_repo / "code/artifacts/experiments/legacy-replay/results/s9v3"))
A = BASE / "s9_age.json"          # 60k/120k（含压力行）
B = BASE / "s9_age_2040.json"     # 20k/40k
OUT = BASE / "s9_age_merged.json"


def load(p):
    d = json.load(open(p, encoding="utf-8"))
    for k in ("meta", "rows", "zero_rows"):
        if k not in d:
            sys.exit(f"{p} 缺字段 {k}")
    return d


def main() -> int:
    a, b = load(A), load(B)
    la = {r["layer"] for r in a["zero_rows"]}
    lb = {r["layer"] for r in b["zero_rows"]}
    if la & lb:
        sys.exit(f"两段层有重叠：{sorted(la & lb)}")
    frames_a = {r["frame"] for r in a["zero_rows"]}
    frames_b = {r["frame"] for r in b["zero_rows"]}
    if frames_a != frames_b:
        sys.exit(f"两段帧集不一致：A {len(frames_a)} B {len(frames_b)}")
    if any(r.get("valid") is False for r in a["rows"] + b["rows"]):
        sys.exit("存在 valid=False 的行，不应进入合并评估")
    meta = dict(a["meta"])
    sig = dict(meta.get("signature") or {})
    sig["layers"] = sorted(la | lb)
    meta["signature"] = sig
    meta.update(
        merged_from=[A.name, B.name],
        merged_layers=sorted(la | lb),
        merged_rows=len(a["rows"]) + len(b["rows"]),
        merged_zero_rows=len(a["zero_rows"]) + len(b["zero_rows"]),
        merged_pressure_rows=len(a["rows"]) - len(a["zero_rows"]),
        merged_note="两段均为 40-239 帧、同一 v1 表、同一裁剪规则；20k/40k 段无压力行",
        rows=len(a["rows"]) + len(b["rows"]),
        paired_rows=len(a["zero_rows"]) + len(b["zero_rows"]),
        valid_rows=len(a["rows"]) + len(b["rows"]),
        complete=True,
        acceptance_pass=None,
        merged_acceptance_note=("每段单独因配对行<4000 未过预注册门；"
                                "合并后配对行 %d ≥ 4000，按预注册口径过门"
                                % (len(a["zero_rows"]) + len(b["zero_rows"]))),
    )
    # fresh-only 两段各 400 条，必须合并（否则评估器判"未生成"，把预注册次判据 4 变成缺失）
    fa = a["meta"].get("fresh_only") or []
    fb = b["meta"].get("fresh_only") or []
    meta["fresh_only"] = fa + fb
    meta["fresh_only_rows"] = len(fa) + len(fb)
    # 计数类字段必须两段求和，不能只抄 A 段（否则裁剪/自检统计只有半张表）
    for key in ("trimmed_paired", "trimmed_pressure", "invalid_over_budget_before_trim",
                "paired_over_budget_before_trim", "zero_age_checked", "zero_age_matches",
                "slot_count", "forwards", "batch1_equivalent_forwards", "gt_boxes",
                "predicted_boxes", "fallback_new", "fallback_returned",
                "fallback_missing_history", "empty_predictions"):
        va, vb = a["meta"].get(key), b["meta"].get(key)
        if isinstance(va, int) and isinstance(vb, int):
            meta[key] = va + vb
    out = dict(meta=meta,
               rows=a["rows"] + b["rows"],
               zero_rows=a["zero_rows"] + b["zero_rows"])
    json.dump(out, open(OUT, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"写出 {OUT.name}: rows={len(out['rows'])} zero_rows={len(out['zero_rows'])} "
          f"layers={meta['merged_layers']} 帧={len(frames_a)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
