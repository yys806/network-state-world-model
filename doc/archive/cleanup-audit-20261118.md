# 仓库清理审计表（2026-11-18）

> 背景：2026-11-16 的仓库清理在磁盘上删除了 27 个文件，但**从未提交**。今天（2026-11-18）工作区一直是「45 files changed, 130 insertions(+), 16252 deletions(-)」的脏状态。
> 处置原则（GPT-6.2-sol 指导）：**整批提交与整批回滚都不做**。先冻结证据 → 逐项内容去向审计 → 只对确认无误的部分动手。
> 本表只记录 27 个删除项；另有 18 个修改项（AI_CONTEXT / docs / 记录 下的索引类文件）不在此列。

## 一、证据冻结（动手前已保存，仓库外）

| 文件 | 内容 |
|---|---|
| `D:\hermes-yan\cache\pijwm-cleanup-audit\status_porcelain_v2.txt` | 完整工作区状态（含未跟踪） |
| `...\diff_name_status.txt` | 45 项变更的 A/M/D 分类 |
| `...\diff_numstat.txt` | 每文件增删行数 |
| `...\untracked_list.txt` | 46 个未跟踪文件清单 |
| `...\before-cleanup.patch` | 二进制完整补丁（1.6 MB） |
| `...\head_commit.txt` | 清理前 HEAD = `c73fcac45e52ab3f127f56915b32687be1ff4f7e` |

## 二、处置结果

**27 个删除项全部从 HEAD 复原到 `doc/archive/20261118-pre-migration/`，保持原相对路径；已逐字节与 HEAD 比对，不一致 0 个。**

| 路径 | 数量 | 内容类型 | 唯一内容判断 | 处置 |
|---|---|---|---|---|
| `paper/archive/pi_jwm_ton_draft_zh/` | 3（.tex / .pdf / IEEEtran.cls） | 旧 TON 中文稿 | 论文稿不可重新生成；含独有推导与表述 | **归档保留** |
| `doc/literature-notes/` | 16 | 文献索引、精读笔记、证据矩阵 | 含独有阅读判断与文献映射 | **归档保留** |
| `findings.md` / `progress.md` / `task_plan.md`（根目录） | 3 | 旧场景（STEP 6.4N）工作日志 | **与 `记录/工作日志/` 同名文件内容不同**：根目录版 1700/1661/2112 行，记录版 1503/905/1161 行，记录版是后来的 v11 selector 日志，不能互相替代 | **归档保留** |
| `code/artifacts/reports/pi_jwm_v11_selector_finalization_20260719/` | 4 | 一次收尾的分析报告 | 含独有分析结论 | **归档保留** |

## 三、为什么没有直接删

`.tmp/v2u4real_r2_01/index_view/` 下确实存在这 27 个文件的副本（135 MB、10-26 生成）。但该目录**未被 git 跟踪**，属于临时目录，随时可能被清理，不构成稳定保留位置。按「完全相同的副本必须已有稳定保留位置才允许直接删」的标准，它不合格。

## 四、仍未处理的部分

- **18 个修改项**（`AI_CONTEXT/*.md`、`docs/*.md`、`记录/工作日志/*.md` 等）暂不提交，其中 `AI_CONTEXT/00_PROJECT_STATE.md` 与 `docs/*` 是 11-16 清理时同步改的索引；今天另在 `00_PROJECT_STATE.md` 顶部加了历史警告，在 `AI_CONTEXT/` 新增 `00_CURRENT_STATE.md`。
- **46 个未跟踪文件**（`doc/literature-notes/zotero-clean/2026-11-01/` 下的文献清理快照）未处理，属于另一件事。
- 是否把 `doc/archive/20261118-pre-migration/` 单独提交，留待研究者确认；本轮**不执行 `git add -A`**。

## 五、复核命令

```
cd /d/shen/PKU/PIJWM
git show HEAD:paper/archive/pi_jwm_ton_draft_zh/pi_jwm_ton_draft_zh.tex | cmp - doc/archive/20261118-pre-migration/paper/archive/pi_jwm_ton_draft_zh/pi_jwm_ton_draft_zh.tex
ls doc/archive/20261118-pre-migration/
```
