# PI-JWM

**Physical-Information Joint World Model** — 车—无人机—路侧协同感知中，**在有限带宽与硬截止期下决定传哪些 BEV 特征块**，使三维检测质量最大化。

> ⚠️ `AI_CONTEXT/00_PROJECT_STATE.md`、`AI_CONTEXT/05_EXPERIMENTS.md`、`记录/8.12之后推进.md` 记录的是 2026 年 6–10 月的 **AirFogSim 世界模型阶段**（STEP 1–6.4N、P4 门禁、locked_test 封存），属历史证据，**不描述当前方向**。当前方向与结论以本文件为准。

---

## 一、现在做到哪一步（2026-12-01）

研究链条走到「**先立靶子**」这一段：把冻结检测器上的率—精度前沿测出来，给后面的价值模型定对手和验收线。

| 环节 | 状态 | 结论 |
|---|---|---|
| 底座选定 | 完成 | V2XViT 官方权重，权重可用集合里最强（本地 1223 帧实测 AP@0.5 = 37.85） |
| 评价标准 | 完成 | 只能用 AP：分类准确率的分母由方法自己控制，召回率可靠撒框刷高 |
| 率—精度前沿 | 完成 | 180 kB 只花 3.78% 字节拿 35.87，比全传低 1.98；360 kB 的 T1 花 7.66% 字节拿 38.71，反超全传 0.85 |
| 挑块归因 | 完成 | S3 与 P3 预算、块数、压缩强度全同，只差挑哪 20 块，差 26.54 分 |
| 结构消融 | 完成 | 放开头部块数 K 后单段在 360 kB 追平两段（37.11 vs 37.16），「两段式」不是必需 |
| 质量映射 | 起步 | 3×3 组删除造标签已在 24 帧跑通，全集 1223 帧在跑；映射尚未训练 |
| 真实信道 | 未开始 | 丢包、时延、真实编解码都没接 |

## 二、核心结果（AirV2X 单场景 1223 帧，V2XViT 冻结）

| 配置 | 字节/帧 | 占全传 | 块/帧 | AP@0.3 | AP@0.5 | AP@0.7 |
|---|---:|---:|---:|---:|---:|---:|
| 全传 INT8 | 4,808,216 | 100% | 450.0 | 38.78 | **37.85** | 18.86 |
| S3 能量挑块 · 180 kB | 181,535 | 3.78% | 36.0 | 38.51 | 35.87 | 19.07 |
| T1 两段式 · 360 kB | 368,087 | 7.66% | 258.2 | 40.39 | **38.71** | 20.06 |
| T2 两段式 · 180 kB | 184,307 | 3.83% | 56.2 | 38.61 | 36.06 | 19.06 |
| U1 均匀 · 180 kB | 177,985 | 3.70% | 38.6 | 36.90 | 33.77 | 13.90 |
| P3 随机挑块 · 180 kB | 182,389 | 3.79% | 39.7 | 18.21 | 9.33 | 2.35 |

**配对 bootstrap（@0.5，点估计与 95% 区间）**：S3@180 kB 减全传 = −1.99 [−2.73, −1.27]；T1@360 kB 减全传 = +0.85 [0.21, 1.45]（@0.7 为 +1.21 [0.58, 1.82]）；S3 减 P3 = +26.54 [25.46, 27.64]；S3 减 U1 = +2.10 [1.30, 2.84]。

**留出集 1087 帧同向**：T1@360 kB 38.99、全传 38.12、S3@180 kB 36.19。

三条可以直接引用的结论：

1. **省带宽不等于掉精度。** 3.78% 的字节只换 1.98 分的代价，且 360 kB 工作点上反超全传。
2. **挑哪儿比压多狠重要一个量级。** 同预算只换位置的差值是 26.54 分，而相对均匀铺满的纯增量只有 2.10 分。
3. **手工规则已经调到头。** 头部块数、尾部排序、分不分段三个旋钮都试过，AP 在 38.7 附近封顶；再往上只能换机制。

## 三、仓库结构

```text
PIJWM/
|-- AGENTS.md                     常驻规程（读写边界、证据规则、提交纪律）
|-- README.md                     本文件：当前方向与结论
|-- AI_CONTEXT/                   给外部模型的状态与导航（多数文件属旧阶段）
|-- code/
|   |-- src/pi_jwm/               可复用模块（多为 AirFogSim 旧阶段）
|   |-- scripts/
|   |   |-- airv2x_pipeline/      当前主线全部实验脚本 + README（先读它）
|   |   `-- *.py                  AirFogSim 与早期探针脚本
|   |-- artifacts/                本地产物（.gitignore 排除，只提交 manifests/）
|   |   `-- manifests/            结果清单与关键数字的机读记录
|   |-- reference/                第三方代码（V2XViT/OpenCOOD、V2U4Real 等，不入库）
|   `-- tests/
|-- docs/                         架构、代码索引、协作约定、数据契约
|-- 记录/                          理论定义、计划、工作日志、接续记录（中文主文档）
`-- pyproject.toml
```

## 四、从哪读起

1. [`AGENTS.md`](AGENTS.md) — 仓库规程，证据与写入边界都在这里。
2. [`code/scripts/airv2x_pipeline/README.md`](code/scripts/airv2x_pipeline/README.md) — 当前主线的脚本清单、每个脚本干什么、运行口径。
3. [`code/artifacts/manifests/pi_jwm_airv2x_selection_2_3_x_20261201.json`](code/artifacts/manifests/pi_jwm_airv2x_selection_2_3_x_20261201.json) — 2.3.x 全部结果的机读摘要（数字、区间、脚本、已知限制）。

补充：[`记录/PIJWM主文档.md`](记录/PIJWM主文档.md)（理论、方法、数据与评测的固定定义）、[`docs/CODE_INDEX.md`](docs/CODE_INDEX.md)（代码定位）、[`docs/COLLABORATION_GUIDE.md`](docs/COLLABORATION_GUIDE.md)（人与模型的职责与解释规则）。

## 五、怎么跑

脚本保留云端绝对路径（`/home/ubuntu/...`），换机器先改 `--ckpt` 与 `--data`。

```bash
# 五种策略在 180 kB / 360 kB 下的 AP 与字节账（1223 帧全集，单档约 3 小时）
python code/scripts/airv2x_pipeline/s3_verify.py --data /path/to/val --ckpt /path/to/v2xvit.pth

# 头部块数 K 扫描（136 帧调参集）
python code/scripts/airv2x_pipeline/s3_khead.py --dev

# 全场统一 tau 扫描
python code/scripts/airv2x_pipeline/tau_sweep.py --dev
```

依赖：PyTorch + OpenCOOD（本地 checkout 在 `code/reference/`）。1223 帧整批需要 ≥24 GB 显存的 GPU。

## 六、评测口径与边界

- **指标**：类别无关 BEV AP，OpenCOOD 按帧分块累计口径，不是跨帧重排的标准 AP，也不能与论文官方 mAP 直接比。
- **样本**：单一场景 1223 帧连续录制、单种子、单检测器（权重冻结）。跨路口、跨天气不能外推。
- **接收端**：块全到、零时延、无丢包；字节数为 INT8 + zlib + 8 字节块头的估算，不是空口实测。
- **未解释的机理**：为什么少传反而更高（T1@360 kB 反超全传），目前只有候选解释（去噪、注意力稀释、轻微截断的正则化），未做消融。

## 七、历史阶段（不要与当前混）

2026 年 6–10 月跑的是另一条线：AirFogSim 车—无人机网络状态世界模型 + 规划器（STEP 1–6.4N），带 `locked_test` 封存、P4 门禁、双种子验收协议。

- 状态记录：`AI_CONTEXT/00_PROJECT_STATE.md`、`AI_CONTEXT/05_EXPERIMENTS.md`、`记录/8.12之后推进.md`。
- 代码：`code/src/pi_jwm/airfogsim_*.py`。
- 该线的门禁（P0 → P1 → P2 → P4 → P6 → P7+）仍按原协议执行，`locked_test` 保持封存；但它**不描述现在做的协同检测与块级传输研究**。

## 八、环境

```powershell
cd D:\shen\PKU\PIJWM
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[experiments]"
```

AirFogSim 旧线保持独立环境（`conda activate airfogsim`），不要把 PI-JWM 模型代码复制进去。

## 九、引用

- V2XViT — *V2X-ViT: Vehicle-to-Everything Cooperative Perception with Vision Transformer*, ECCV 2022.
- AirV2X-Perception — arXiv:2506.19283.
- OpenCOOD — 协同感知开源评测框架。
