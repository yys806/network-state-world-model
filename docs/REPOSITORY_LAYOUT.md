# PI-JWM 仓库目录

先从 [项目进度](../records/进度.md) 看当前研究状态，再按问题找到阶段计划、任务、代码或证据。

```text
PIJWM/
├── README.md                 课题简介和目录入口
├── AGENTS.md                 项目协作与科研权限
├── pyproject.toml            Python 包与依赖
├── records/
│   ├── Plan.md               Y 阶段与验收边界
│   ├── 进度.md                当前状态和任务台账
│   ├── task/                 新科研任务
│   ├── error/                新错误档
│   ├── history/              历史任务、旧号、错误及勘误
│   └── handoff/              项目交接摘要
├── code/
│   ├── src/pi_jwm/           可复用 Python 实现
│   ├── scripts/              实验和维护入口
│   ├── configs/              版本化配置和结构定义
│   ├── tests/                软件和数据接口测试
│   ├── reference/            第三方代码和模拟器
│   └── artifacts/            experiments/、manifests/、reports/ 与历史证据
├── dataset/                  本机实验输入
├── docs/                     方法、配置说明、索引与旧文档
└── paper/                    正式稿件和供审阅的图表
```

## 按什么找代码和材料

| 要找的东西 | 从这里进入 |
|---|---|
| 现阶段 Y1 质量映射 | [Y1 脚本入口](../code/scripts/y1_quality_map/README.md)及[对应进度](../records/进度.md) |
| AirV2X 选块与压缩实证 | [选块、字节账和评测入口](../code/scripts/airv2x_pipeline/README.md) |
| 可复用实现和旧 AirFogSim 系统 | [Python 包导航](../code/src/pi_jwm/README.md)及[实验脚本导航](../code/scripts/README.md) |
| 默认参数和数据结构 | [版本化配置](../code/configs/README.md)及 [方法和接口合同](contracts/) |
| 结果、预测、权重、图表 | [产物目录](../code/artifacts/README.md)，优先查任务对应的运行清单 |
| 质量映射、时效性复算和权重重载 | [迁移体检](MIGRATION_HEALTH_20261215.md) |
| 历史任务、组会和错误 | [历史档案](../records/history/README.md)和 [冲突勘误](../records/history/冲突与勘误.md) |

旧阶段的 Python 模块和脚本继续使用仍有调用方的原路径。活跃入口按阶段分组，第三方模拟器与 PI-JWM 源码各有入口。已经纳入审计的历史设备、训练和封存协议均保留可追溯路径。

## 已归位的路径

| 原处 | 现处 |
|---|---|
| `code/scripts/configs/` | [code/configs/](../code/configs/README.md) |
| `docs/contracts_PIJWM_*.md` | `docs/contracts/PIJWM_*.md` |
| `docs/archive-2/` | [docs/archive/](archive/README.md) |
| `docs/SynthSoM数据/` | [docs/project-notes/synthsom/](project-notes/synthsom/README.md) |
| `dataset/runs/` | `code/artifacts/reports/legacy-agent-runs/` 中保留实验材料、分析报告和可复核产物。旧调用内容已移出项目。 |
| `literature/pcni-papers/` | `code/artifacts/literature/pcni-papers/`，本机旧参考资料。正式文献通过 Zotero 管理。 |

本机[路径与哈希清单](../code/artifacts/audit/repository-layout-20261215/file-moves.csv)可逆查 423 个移动文件。源文件与移动后初始字节一致，配置里的仓内路径再做单独调整。历史实验回执保留原版本。

本机[逐文件清点](../code/artifacts/audit/repository-layout-20261215/summary.json)、[Python 导入清单](../code/artifacts/audit/repository-layout-20261215/python-imports.jsonl)和[本机文件清单](../code/artifacts/audit/repository-layout-20261215/local-file-inventory.csv)留有核查记录。静态扫描覆盖当时工作树的 1,420 个 Python 文件，均可解析。封存数据和本机生成缓存按目录边界处理。

工作树仍只有仓库根目录。空的仓库级 `.codex/` 和 `.agents/` 已移除，技能由用户级配置管理。已有 `.venv/` 和 `.syslib/` 属于本机运行环境，旧 WSL 脚本仍有引用。

本轮配置、历史快照与接口测试在相应本机环境通过。完整历史注册表仍报缺少 2026-09-23 正式数据的本机目录 `code/artifacts/formal_dataset/pi_jwm_formal_dataset_v1_h2_l4_20260923_causalfix1`。保留原证据路径和待补状态，目录迁移不补造历史数据。两个本来未跟踪的 AirV2X 诊断脚本留在原处，未纳入本次变更。
