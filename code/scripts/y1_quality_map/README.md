# Y1 质量映射实验入口

## 当前可从仓库定位输入的入口

| 入口 | 对应工作 |
|---|---|
| `y132_setnet11.py` | 11 维集合质量估计，沿用连续帧五折和五帧隔离带 |
| `y132_temporal_holdout.py` | 同场景不同时段与跨场景诊断 |
| `y132_cross_scene11.py` | 从场景 A 到 B 的质量预测，显式提供 `--feat-b` |
| `y132_kill_experiment.py` | 旧 3.2.5 的候选集合选择对照 |
| `gen_subset_labels.py --selftest` | 从本机归档检查标签采样和字节账 |
| `gen_subset_labels.py --check-runtime --config <配置> --weights <权重>` | 在启动 GPU 前核对历史标签使用的文件与模块 |
| `y2_age_discount.py` | 内容时效诊断，可显式回放 2.7.5 的历史特征口径 |
| `test_delivery_ledger.py` | 截止时刻和交付账本的 CPU 自检 |

默认输入是 `code/artifacts/experiments/hermes-yan-20261215/results/` 的本机迁移副本。`PIJWM_Y1_RESULTS` 可指定含 `s9v2/`、`s9v3/` 和 `s9v4/` 的等价输入根。默认输出按次新建到 `code/artifacts/experiments/y1_quality_mapping/`，禁止写回输入或迁移快照。本次验证了命令帮助、3,867 条样本及其块张量、帧分折和防覆盖。完整的训练与推理另行验收。

## 这批代码覆盖什么

| 阶段 | 代表文件 |
|---|---|
| Y1.0 可辨识性闸门 | `y1_identifiability.py` |
| Y1.1 造标签 | `gen_subset_labels.py`、`s9_age_gen.py` |
| Y1.2 模型阶梯 | `y1_setnet.py`、`train_estimator.py`、`s9_setnet.py` |
| Y1.3 验收 | `y1_audit_setnet.py`、`y13b_fast_v2.py`、`verify_fast_equiv.py` |
| Y1.3.2 补输入信息 | `y132_features.py`、`y132_bias_branch.py`、`y132_rootcause.py`、`y132_error_decomp.py` |
| Y1.4 审计与修正 | `y1_pool_audit.py`、`c51_recheck.py`、`verify_fix.py` |
| Y1.5 跨场景 | `y1_cross_scene.py`、`y1_two_scene.py`、`s8_*.py` |
| Y1.6 误差诊断 | `y1_gd_diag.py`、`y1_recall_at_m.py` |
| 探测与诊断 | `probe_*.py`、`diag_*.py`、`scan_*.py` |

## 历史诊断和依赖

其余脚本中仍有原 Hermes、Linux 云端和 Colab 路径。先从 [历史任务](../../../records/history/README.md) 核对对应输入、参数、命令与产物，再决定是否适配。保留早期用于研究对照的实现及旧切分证据。待决研究问题见 [当前进度](../../../records/进度.md)。

完整标签生成在有原始数据的服务器执行。`--check-runtime` 按保存标签记录的哈希核验配置和权重，并从当前 Python 搜索路径定位 OpenCOOD 和原编解码模块。具体差异见 [迁移复查](../../../docs/MIGRATION_HEALTH_20261215.md#2026-12-16-复查)。
