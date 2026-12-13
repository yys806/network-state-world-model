# Y1 质量映射实验代码（从 hermes-yan 迁入）

- 迁移时间：2026-12-13 19:20
- 迁移原因：**违反 Research-Rule R1.4 第 5 条**——「要跑的实验代码只进 `D:\shen`，hermes-yan 的 code 只放做图 / 做 PPT / 一次性小工具」。
- 迁入数量：**196 个 py**（原 `D:\hermes-yan\projects\PIJWM\code\`）
- 留在原处：`migrate_y1_numbers.py`（改编号的一次性治理工具，不属于实验代码）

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

## 已知依赖（跑之前必须确认）

这些脚本原本在 `D:\hermes-yan\projects\PIJWM\code\` 下运行，**依赖相对路径**（如 `../results/s9v4/`、`../record/`）。迁入本目录后**路径不再成立**，跑之前必须：

1. 把 `P = Path(r"D:/hermes-yan/projects/PIJWM")` 这类根路径改成 `D:/shen/PKU/PIJWM`，或者
2. 用环境变量传入数据根目录。

**这一项尚未修改**，等下次真正跑实验时逐脚本处理，不在本次迁移范围内（避免一次改 196 个文件出错）。

## 重要：结果文件没搬

`D:\hermes-yan\projects\PIJWM\results\` 下的 json 结果**仍在原处**，因为 R1.4 规定 hermes-yan 的 `results/` 就是放临时产物的。论文要用的最终结果需要另行归档到 `D:\shen\PKU\PIJWM\code\artifacts\`。

## 跑法与口径（必读）

- 固定跑法见 `D:\hermes-yan\projects\PIJWM\code\快速训练跑法.md`（15 进程并行、每进程 1 线程、batch=64；batch 改大会训练不足、线程数≥8 会改结果）
- 数字权威：`3.0.4`（帧内 0.7965 / 跨帧 0.6691 / 10–19 段 0.0836 / k≥20 段 0.0858 / 全局 MAE 0.0717）
