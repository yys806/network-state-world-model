# airv2x_pipeline — 车-机-路协同检测与块级传输实验脚本

本目录是 2026-11-28 至 12-01 期间跑 AirV2X 传输选择实验的全部脚本，从云端工作目录原样归档，**脚本内的绝对路径（/home/ubuntu/...）保持原样**，换机器跑要改 `--ckpt`、`--data` 等参数。

`verify_holdout.py` 与 `bootstrap_local.py` 默认读取项目内保存的 2.3.3 逐帧结果。`check_detector_weights.py` 使用本项目归档的 AirV2X 源码和权重做 CPU 检查。执行环境与适用范围见 [迁移体检](../../../docs/MIGRATION_HEALTH_20261215.md)。

## 2.3.x 主线（挑块与压缩实证）

| 脚本 | 作用 | 对应任务 |
|---|---|---|
| `s3_verify.py` | 五种策略（U1/S3/P3/T1/T2）在指定预算下的 AP 与字节账；内置 `fill_u1/fill_s3/fill_p3/fill_head/fill_two` 五个装填函数 | 2.3.3 |
| `s3_khead.py` | 把头部块数 K 参数化，扫 K=4…48 | 2.3.4 |
| `tau_sweep.py` / `tau_sweep_b.py` | 全场统一 τ 的扫描（预算 × τ 矩阵） | 2.3.0 |
| `v2xvit_blockmask_v2/v3/v4.py` | 给 V2XViT 注入块掩码与逐块 τ 的补丁（v4 是最终版） | 2.2.x–2.3.x |
| `verify_holdout.py` | 不依赖 opencood，自己用 tp/fp/gt 复算 holdout AP，核对切片拼接口径是否可信 | 2.3.3 |
| `bootstrap_ci.py` / `bootstrap_local.py` | 帧级配对 bootstrap，给主结论的置信区间 | 2.3.3 |
| `perblock_tau.py` | 逐块非均匀截断（按排名分档：头部保真、中段压狠、尾部不传） | 2.3.2 |
| `probe_bytes_v31.py` | 逐块真实字节探针（修掉旧版分母错位与只给中位数两个错） | 2.1.x |

## 质量映射（3.1 起步）

| 脚本 | 作用 |
|---|---|
| `qmap_label.py` | 3×3 组删除造标签：逐组掩码、重跑检测、记录 TP/FP 变化 |
| `qmap_analyze.py` | 标签分析（分组粒度、价值分布） |
| `test_qmap_analyze.py` / `test_oracle_fixed.py` | 分析脚本的自检 |

## 工具与探针（非主线）

- 数据获取：`dl_scene.py`、`dl_val_parallel.py`、`dl_val_stream.sh`、`dl_val2.sh`、`extract_now.sh`、`extract139.sh`
- 环境：`setup_env.sh`、`setup_env2.sh`、`patch_nocamera*.py`
- 早期探针与分析：`budget_sweep.py`、`eval_budget.py`、`energy_budget.py`、`prefix_curve.py`、`full_set.py`、`controls.py`、`rules2x2.py`、`coverage.py`、`byte_audit.py`、`audit_sets.py`、`coarse_probe.py`、`coarse_refine.py`、`diag_equalcount.py`、`diag_fixed.py`、`axis_test.py`、`coord_check.py`、`oracle_gate.py`、`oracle_gate_fixed.py`、`probe_enc.py`、`night_pipeline.sh`

未逐条核过的脚本，用途以文件头 docstring 为准，不要按文件名推定。

## 运行口径

- 帧集：AirV2X `2025_05_06_08_16_50`，1223 帧；调参集为其前 136 帧，其余 1087 帧作留出。
- 检测器：V2XViT 官方权重，冻结不训练。
- 块：BEV 特征图 24×24 格一块，6 个远端源共 450 块/帧；自车不传不量化。
- 字节：逐块 τ 截断 → INT8 → zlib → 加 8 字节头。
- 评测：OpenCOOD 按帧分块累计、类别无关 BEV AP。
