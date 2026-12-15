# PI-JWM 历史档案

2026-12-15 从 Hermes 项目目录复制历史源档。历史原件保留原路径和文件名，用来核对旧链接和研究说法。较早的 AirFogSim 轨迹、旧研发记录与正式证据仍沿仓库原位置保留。

| 入口 | 内容 |
|---|---|
| [历史任务总表](任务总表.md) · [错误总表](错误总表.md) · [新旧编号表](hermes-yan/历史编号映射.csv) | 285 个历史号各有一页，回查 287 份任务原档及旧台账。错误档沿关联任务或独立错误号检索。 |
| [冲突明细](冲突明细.md) · [冲突与勘误](冲突与勘误.md) | 完整索引旧台账 59 条冲突，前者链接原文，后者说明现行采用的口径和待核边界。 |
| [原进度](hermes-yan/record/进度.md) · [原计划](hermes-yan/record/Plan.md) · [阶段定稿](hermes-yan/record/2.6.3-GOV--Y阶段体系v1.md) | 796 份记录及历史材料，含 29 份项目根错误目录下的 Markdown。状态以新进度页为入口。 |
| [原交接](hermes-yan/handoff/handoff-20261214155638.md) · [旧结果索引](hermes-yan/archive/结果产物状态索引.md) | 141 份交接与汇报资料及 19 份归档；还收存了关键文献核对索引和旧训练说明。 |
| [原结果目录](../../code/artifacts/experiments/hermes-yan-20261215/results/) · [CPU 复算回执](../../code/artifacts/experiments/hermes-yan-20261215/verification-20261215.json) | 389 份结果及产物，沿用 `s9v4` 等原有子路径。在旧记录遇到 `results/...` 时从此入口定位。 |
| [复制校验](hermes-yan/复制校验.json) | 源与目标路径、字节数、SHA-256。全量档案、预测、检查点、未发表稿和该清单均是本机副本。 |

源档快照对应 Hermes 的 PI-JWM 项目提交 `31477eb`，并包含当时工作目录里已有但未提交的交接材料。源目录和 Obsidian 未写入。当前进度入口在 [进度.md](../进度.md)。

## 额外工作树

Git 保留仓库根目录一个工作树。移除 6 个额外工作树并清理 1 个失效登记之前，校验了分支、提交和各自的本地内容。原分支仍保留，所有移除的 HEAD 均可从 `main` 的历史访问。

[本地恢复索引](../../code/artifacts/worktree-backups/20261215/index.json) 按原工作树列出备份。每份 `restore.json` 记录原 HEAD、分支、工作区文件和校验值。`working-tree.patch` 用于检查已跟踪改动，`staged.patch` 记录当时暂存的内容，`files/` 保留变更、未跟踪文件和需保存的忽略文件。恢复时先在原 HEAD 检出，再按相应索引恢复文件和改动状态。
