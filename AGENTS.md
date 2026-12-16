# PI-JWM 协作约定

## 接续与授权

- 先读全局规则 D:/shen/OB/RULE/Codex-Research-Rule.md、[当前进度](records/进度.md)和[阶段计划](records/Plan.md)，再查任务、历史错误和实际证据。全局规则在本机维护，其他设备无法读取时须先核实授权。
- 研究者决定立项、任务号、阶段、路线、验收与推进。各项目从 0.0.1 独立计数，实际占号以进度登记为准。组会用 P 加六位日期。每有可验证进展，当轮更新进度和任务档。旧号、失败与勘误保留在 records/history/。
- 在获批范围内自主安排实现细节。外部 Agent 仅限研究者主动指定。未经单独授权不改 OB，不外发未公开材料，不启用远端、付费资源或封存测试集。
- 只保留 main。验收通过或终止时默认推送一次，组会定稿单独推送。提交前检查范围、证据和敏感内容，推送后核实远端。

## 项目约定

- 主线为车、无人机与路侧协同感知，研究有限带宽与截止期下的特征块传输。以 Y1 质量映射和 Y2 时效性为先，接续看 Plan.md。Y4 世界模型与 Y5 决策器按现行数据和新定义重做。旧 AirFogSim 模型、规划器、权重、00–06 与 P/Step 档只供回查。
- code/src/pi_jwm/ 存可复用实现，code/scripts/ 为入口，code/tests/ 为测试，code/reference/ 为第三方实现。dataset/ 输入，code/artifacts/ 输出，manifests/ 存可公开的证据索引。查 docs/MIGRATION_HEALTH_20261215.md 了解服务器依赖。旧脚本工作副本在 code/artifacts/experiments/legacy-replay/，不得覆盖迁入原件。
- 保持样本、跨场景切分、预算、截止期和检测指标一致，发现泄漏或不公平对照立即暂停相关工作。未获批准不得接触 locked_test。整理前查依赖、活跃任务、哈希和恢复方案，保留单一主工作目录。
- 正式文献用 zotero-me 指向 PKU → PIJWM（PXDR9FBZ），沿用十个主题类和既有收件箱。有 paper/pku-network.toml 配置的三个北大入口只按需手动调用。公开仓库禁止提交原始数据、非公开文稿、内部评审和密钥。
