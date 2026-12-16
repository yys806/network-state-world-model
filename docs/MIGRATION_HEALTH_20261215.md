# PI-JWM 迁移体检（2026-12-15）

研究者确认现阶段优先做新数据集上的质量映射（Y1）和时效性（Y2）。未来在新定义下重做世界模型（Y4）和决策器（Y5）。旧 AirFogSim 代码、权重和结果供回查。本次只验工程接续和已存结果的复算，未登记 `0.0.1`、重训模型、启动 GPU 或访问封存测试数据。

## 验收结果

| 范围 | 本机核验结果 |
|---|---|
| Y1 跨场景运行 | 用 `u_final11_robust.pt` 对场景 B 的 12 帧、1,437 条已存特征和标签重新预测。平均绝对误差 0.0438、帧内排序相关中位数 0.5019、全样本排序相关 0.4548，与 `3.2.3` 留档一致。旧权重没有保存输入稳健化统计量，按原代码仅用场景 A 重建。原跨场景验收状态仍为未通过。 |
| Y1 历史选块 | 从两份 `3.2.5` 保存预测重新算 100 帧、6 种方法的平均后悔值。集合网 0.0113 / 0.0101，能量规则均为 0.0145。复算使用逐行标签，随机种子 1 的运行来源仍待核实。 |
| Y1 标签采样入口 | `gen_subset_labels.py --selftest` 从项目内三个历史帧读取零龄块，检查 15 个候选的唯一性和字节账，全部通过。自检不调检测器。 |
| Y1 权重 | 归档中的 7 份 SetNet 权重均按实际参数尺寸严格加载并完成 CPU 前向。`u_final11.pt` 实际输入 7 维，内部字段和文件名都写 11 维。原档保留，11 维稳健方案使用 `u_final11_robust.pt`。 |
| Y2 内容时效 | 用归档权重和 6,857 条标签重跑 `2.7.5`，14 个输出字段逐项一致。历史开关重放了当时误用源顺序作空间行、误用实际字节作预算特征的口径。两项分别见 C52 和 `2.7.6`。默认入口沿用已纠正的特征口径，历史值用于留档核对。 |
| Y2 交付时效 | 截止时刻、部分到达、缓存和随机擦除等 14 项 CPU 自检通过，生成的完整回执与 `2.4.1` 原存 JSON 相同。使用固定输入与随机种子，实测链路泛化仍待后续研究。 |
| 检测结果复算 | 从 `2.3.3` 保存的逐帧真阳性、假阳性和标注数重算 72 项 AP（平均精度），最大差 0.00004919 个百分点。对同一份 1,223 帧原记录重做 1,000 次抽样，置信区间 JSON 与原档逐字段一致。这里的留出帧来自已保存验证结果。 |
| 两套检测权重 | 本机存档 `airv2x_code.tgz` 含对应 OpenCOOD 源码，按 SHA-256 校验后解包到本项目。WSL 用仓内 `.venv` 严格加载 V2XViT（297 个张量）和 Where2comm（148 个张量）。两者均用 32×32 合成输入网格完成 CPU 前向，分类和回归输出齐全且数值有限。 |
| 旧资产抽查 | 本机 `code/artifacts` 在排除备份、封存和测试目录后，盘点 992 个 PyTorch 文件。979 个以 CPU 受限模式读取，13 个旧权重或轨迹需要额外的序列化类型。文件盘点不等于逐一恢复了这些历史模型。 |

## 复查入口

从仓库根运行。下列命令默认从项目内的历史快照读取，结果输出到终端。选择保存输出时使用独立路径。

```powershell
python -B -X utf8 code/scripts/audit_migrated_workspace.py
python -B -X utf8 code/scripts/y1_quality_map/gen_subset_labels.py --selftest
python -B -X utf8 code/scripts/y1_quality_map/test_delivery_ledger.py
python -B -X utf8 code/scripts/airv2x_pipeline/bootstrap_local.py
wsl.exe --cd /mnt/d/shen/PKU/PIJWM --exec env LD_LIBRARY_PATH=/mnt/d/shen/PKU/PIJWM/.syslib CUDA_VISIBLE_DEVICES=-1 .venv/bin/python -B code/scripts/airv2x_pipeline/check_detector_weights.py
```

本机 Windows 验收使用 Python 3.13 与 PyTorch 2.8 CPU。检测器使用仓内的 WSL PyTorch CPU 环境。使用 `audit_migrated_workspace.py --all-weights` 可增加存量文件与哈希清点。

## 本机复算与服务器数据

已验过的 Y1 标签与特征重放、Y2 两个复查入口、已存检测结果复算和两套检测权重均可从 PIJWM 目录运行。其余历史云端和 Colab 启动脚本仍保留旧主机路径。按研究者 2026-12-16 的安排，完整原始数据保存在服务器，本机按归档标签、特征和权重验收。现有权重和结果多数是 Git 忽略的本机文件，备份时以完整项目目录为准。

## 2026-12-16 复查

- 重新核对 Hermes-yan 项目原件、PIJWM 副本及初次迁移的 SHA-256 清单，389 份结果和权重全部一致。用本机副本再次通过跨场景推理、时效结果复算、15 个标签候选、14 项交付账本检查和 72 项检测精度复算。
- 本机 V2XViT 权重的 SHA-256 与原混龄标签签名一致。仓内检测配置来自 11 月 28 日的快照，哈希为 `e6589d4d…`，原混龄标签记录的是 `af84d346…`。在项目副本、历史压缩包和 Hermes-yan 项目档案中未找到匹配配置或 `v2xvit_age_v6.py`。历史任务的依赖索引也记载该补丁位于当时的云端工作目录。重新生成旧标签前，可在服务器运行 `gen_subset_labels.py --check-runtime --config <配置> --weights <权重>`，读取完整哈希、模块定位和检查结果。
- 历史 AirV2X CPU 启动脚本默认从 PIJWM 内的源码归档定位，仍可用 `AIRV2X_REPO` 指定源码路径。本机 `--check-source` 已通过，覆盖源码入口定位。历史整套点云推理仍需对应环境和数据。
- 补存早期信道模块、流水线代码和结果表共 14 份，逐份读回字节一致。旧模块原样自测 6/8，通过的 6 项与失败的 2 项均记录为历史工程事实。两项失败的测试仍写死 −114 dBm，模块默认已更正为 −105.4 dBm。部分旧分配器还引用历史 `afslite`，原缓存路径本机不存在。这批脚本供回查。见[历史补存校验](../code/artifacts/experiments/hermes-yan-20261215/historical-source/20261115-channel-pipeline/copy-verification.json)。

历史口径见 [Y 阶段计划](../records/Plan.md)、[历史任务总表](../records/history/任务总表.md)和[冲突勘误](../records/history/冲突与勘误.md)。本机回执位于 `code/artifacts/audit/migration-health-20261215/`。
