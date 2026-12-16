#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""全量任务号盘点（三遍）：
  第一遍 清单：编号 / 标题 / 字节 / 修改时间
  第二遍 状态：从正文抽「作废/取代/失效/撤回/不通过」标记 → 判定 有效/存疑/作废
  第三遍 交叉：与 进度.md 任务线、冲突记录、archive 对照表比对，报不一致
输出：records/盘点-20261212.md（供外部 agent 评估）
"""

from pathlib import Path as _RepoPath
_repo = _RepoPath(__file__).resolve().parents[3]

import os
import re
from collections import Counter, defaultdict

REC = str(_repo / "records/history/hermes-yan/record")
PROG = os.path.join(REC, "进度.md")
OUT = os.path.join(REC, "盘点-20261212.md")

KILL = re.compile(r"作废|已被取代|被推翻|撤回|不通过|判负|失效|不得再引用|禁止再引用|整段缺失")

def title_of(path):
    try:
        with open(path, encoding="utf-8") as fh:
            for _ in range(6):
                l = fh.readline()
                if not l:
                    break
                l = l.strip()
                if l.startswith("#"):
                    return re.sub(r"^#+\s*", "", l)[:80]
    except Exception:
        pass
    return "?"

def main():
    files = sorted(f for f in os.listdir(REC) if re.match(r"^\d+\.\d+\.\d+(-[A-Za-z0-9.]+)?--.*\.md$", f))
    rows = []
    for f in files:
        p = os.path.join(REC, f)
        txt = open(p, encoding="utf-8", errors="replace").read()
        hits = sorted(set(KILL.findall(txt)))
        head = txt[:400]
        head_kill = bool(KILL.search(head))
        rows.append({
            "id": f.split("--")[0], "num": f.split("--")[0].split("-")[0],
            "stage": (f.split("--")[0].split("-")[1] if "-" in f.split("--")[0] else ""),
            "file": f, "title": title_of(p),
            "size": os.path.getsize(p), "kill_markers": hits,
            "kill_in_head": head_kill,
        })

    # 状态判定
    for r in rows:
        if r["kill_in_head"]:
            r["status"] = "作废/被取代（标题或首段明示）"
        elif r["kill_markers"]:
            r["status"] = "含作废标记（正文内，需人工确认范围）"
        else:
            r["status"] = "有效（未见作废标记）"

    # 第三遍：与进度.md 任务线比对
    prog = open(PROG, encoding="utf-8").read()
    line_ids = set(re.findall(r"^\|\s*(\d+\.\d+\.\d+)\s*\|", prog, re.M))
    missing = [r["id"] for r in rows if r["num"] not in line_ids]
    conflicts = sorted({int(x) for x in re.findall(r"^#+\s*(?:冲突记录\s*)?C(\d+)", prog, re.M)})

    stat = Counter(r["status"] for r in rows)
    seg = defaultdict(list)
    for r in rows:
        a, b, _ = r["num"].split(".")
        seg[f"{a}.{b}"].append(r["id"])

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("# PIJWM 全量任务号盘点（2026-12-12，机器生成）\n\n")
        fh.write(f"- 编号档总数 **{len(rows)}**\n")
        fh.write(f"- 任务线表覆盖 **{len(rows) - len(missing)}** 份；未进任务线 **{len(missing)}** 份\n")
        fh.write(f"- 冲突记录 **{len(conflicts)}** 条（C1–C{max(conflicts) if conflicts else 0}）\n\n")
        fh.write("## 状态统计\n\n")
        for k, v in stat.most_common():
            fh.write(f"- {k}: **{v}**\n")
        fh.write("\n## 按号段\n\n")
        for k in sorted(seg, key=lambda s: tuple(map(int, s.split(".")))):
            fh.write(f"- `{k}.x`：{len(seg[k])} 份\n")
        if missing:
            fh.write("\n## 未进任务线的档\n\n")
            for m in missing:
                fh.write(f"- {m}\n")
        fh.write("\n## 逐份清单\n\n| 号 | 标题 | 字节 | 状态 | 作废标记 |\n|---|---|---:|---|---|\n")
        for r in rows:
            fh.write(f"| {r['id']} | {r['title']} | {r['size']} | {r['status']} | "
                     f"{','.join(r['kill_markers']) or '—'} |\n")
    print(f"盘点写出 {OUT}")
    print("总数", len(rows), "| 状态:", dict(stat))
    print("未进任务线:", len(missing), missing[:10])
    print("冲突记录:", len(conflicts))

if __name__ == "__main__":
    main()
