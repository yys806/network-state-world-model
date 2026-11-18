<!-- ⚠️ 历史档案 —— 非当前项目状态（2026-11-18 加） -->

> ## ⚠️ 本文件是历史档案，不是当前项目状态
>
> 本文件主要记录**旧 AirFogSim 车—无人机网络、网络状态世界模型与规划器**场景（STEP 1 → 6.4N）。
> 除本警告外，正文中的「当前」「已完成」「下一步」等时间性表述**均指旧场景当时的状态**，不适用于当前的多源协同感知 + 包级调度方向。
>
> **当前状态唯一入口：同目录 `00_CURRENT_STATE.md`。**
> 本文的训练步数、权重 SHA、搜索结果（S-CEM / MH-CEM / B512 / B1024）、H4 scoreability 与 Route/Comm/Flow 合同问题**只作历史证据**，不得据此判断新方向的实现程度，也不得引用它们论证新方向。

<!-- 旧档案正文开始 -->

<!-- PIJWM R2-09A 2026-10-27 -->
## 2026-10-27 — R2-09A 确定性 CPU 通信与生命周期闭环

新增 `code/src/pi_jwm/deterministic_cpu_service_lifecycle_v1.py`：独立于 AirFogSim，按显式 Mbps/bit/s、RB 和服务区间计算理论容量，并用整数模拟交付与小数容量 credit 分开记账。任务请求、每个 `packet_id`、RSU 处理、模拟检测成功/失败/未执行和截止失败均分别留痕；终止原因词表包含 `REQUEST_NOT_DELIVERED`、`FEATURE_PACKET_NOT_DELIVERED`、`RSU_PROCESSING_TIMEOUT`、`DETECTION_FAILED` 和 `DETECTION_NOT_EXECUTED`。本轮 15 项专项测试与机器回执 PASS；服务状态为 `SYNTHETIC_ONLY`，没有真实无线、真实检测、GPU、validation/test/locked_test 或训练。截止相等和同刻顺序只作为显式工程测试策略，正式科研参数仍未冻结。

报告：`docs/implementation_records/STEP_R2_09A_DETERMINISTIC_CPU_SERVICE_LIFECYCLE.md`；验收：`code/artifacts/audit/pi_jwm_r2_09a_deterministic_cpu_service_20261027/result.json`。
<!-- END PIJWM R2-09A -->

<!-- PIJWM R2-08 2026-10-27 -->
## 2026-10-27 — STEP R2-08 — 合同软件验收通过，参数待审

已按本轮授权落实车/UAV感知源、LiDAR第一阶段、单逻辑RSU、预设轨迹和固定计算/DAG/Route。100 ms是观测/区域独立到达周期，deadline从目标观测时间起算。25专项+10必要回归通过；正式pending参数仍为null。真实时间/物理无线/数据评价阻塞继承，任务4生命周期NOT_RUN。索引五项仍不一致，只保留本地提交。

合同：docs/contracts/PIJWM_SCENARIO_CONTRACT_V1.md；报告：docs/implementation_records/STEP_R2_08_SCENARIO_CONTRACT_INTERFACES.md；最终验收：code/artifacts/audit/pi_jwm_r2_08_scenario_contract_20261027/final_acceptance_v2/result.json。无数据集访问、GPU、训练或locked_test；只完成任务3合同，不自动开始任务4。
<!-- END PIJWM R2-08 -->

<!-- V2U4REAL R2-07 2026-10-27 -->
## 2026-10-27 — R2-07软件接口核验完成，物理无线仍阻塞

合成车辆动态增删（含零车辆）、UAV逐帧绝对位置、步后时钟/格号与有效RB服务读取通过；两次各8步一致。自有观测保留原生时间标签落后0.1秒，未修复原生步内新位置配旧时钟。SINR/中断、高度、快衰落仍待研究者裁决；不是无线交付PASS，知识索引门未通过不得推送。

记录：docs/implementation_records/STEP_R2_07_AIRFOGSIM_TRAJECTORY_CLOCK_RADIO_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_airfogsim_r2_07_20261027/result.json。只用合成CPU输入，无数据集读取、GPU、训练、非train访问、下载或vendor修改；任务3/4本轮NOT_RUN，不自动启动。
<!-- END V2U4REAL R2-07 -->

<!-- V2U4REAL R2-06 2026-10-27 -->
## 2026-10-27 — R2-06 数据模态审计完成，正式基线仍有前置门

本地固定训练场景两个完整包无RGB；图像解码/投影BLOCKED。64组相机K/E只是数值元数据，UAV外参16键逐帧不同，方向和物理时间关联未建立。LiDAR可用于有限输入/接口验证；正式真实感知基线尚需数据/标签/评价合同。第一阶段仍以LiDAR为主，RGB只保留未来扩展。既有索引五项不同步，推送继续阻塞。

实施记录：docs/implementation_records/STEP_R2_06_V2U4REAL_RGB_LIDAR_MODALITY_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_r2_06_20261027/result.json。仅train/CPU审计；GPU、训练、模型推理、validation/test/locked_test和新下载均未执行。
<!-- END V2U4REAL R2-06 -->

<!-- V2U4REAL R2-05B 2026-10-27 -->
## 2026-10-27 — STEP R2-05B 感知接口与 AirFogSim 软件接入

固定 train 单帧 `1752814590.2` 的车辆/UAV Ouster PCD/YAML 实际读取、字段/有限性/SHA 检查和方案 B 内存来源追溯通过；没有写回原始标签。新增 `PerceptionFrame`/`DetectionResult` 严格合同和确定性 `MockPerception`，7项专项测试通过，Mock不读取标签、不报告精度。`airfogsim` 环境实际运行两次 `AirFogSimEnv` CPU smoke：两个 payload 任务进入 waiting-to-offload 队列，仿真各一步，通信 `data_size` 保持0，软件接入和仿真任务记录 PASS；无线交付为 `BLOCKED_NOT_ATTEMPTED`。基础环境缺 `traci`，因此保留独立阻塞证据；R2-04C 标签回执以只读方式复用。物理对齐仍 `NOT_ESTABLISHED`，不代表新 PI-JWM 场景或真实感知模型已实现。

实施记录：`docs/implementation_records/STEP_R2_05B_V2U4REAL_PERCEPTION_AIRFOGSIM_INTERFACE.md`；合同草案：`docs/contracts/PIJWM_V2U4REAL_PERCEPTION_INTERFACE_CONTRACT_DRAFT_V1.md`；最终软件链证据：`code/artifacts/audit/v2u4real_r2_05b_20261027/airfogsim_cpu_smoke_20261027/acceptance.json`；基础环境阻塞证据：同目录 `acceptance.json`。GPU/训练/`locked_test`/正式检测评价未使用。
<!-- END V2U4REAL R2-05B -->

<!-- V2U4REAL R2-05A 2026-10-27 -->
## 2026-10-27 — STEP R2-05A 感知基线审计（草案待审）

当前门：R2-05A有限审计完成，正式基线NEEDS_RESEARCHER_DECISION、训练BLOCKED。完整候选视觉/RSU/截止时间系统与当前LiDAR车-UAV基线不等价；物理对齐NOT_ESTABLISHED。

实施记录：docs/implementation_records/STEP_R2_05A_V2U4REAL_BASELINE_DATA_EVAL_AUDIT.md；草案：docs/contracts/PIJWM_PERCEPTION_BASELINE_DATA_EVAL_CONTRACT_DRAFT_V1.md；机器证据：code/artifacts/audit/v2u4real_r2_05a_20261027/result.json。未用GPU/locked_test/训练/推理服务；无正式标签写回。
<!-- END V2U4REAL R2-05A -->

<!-- V2U4REAL R2-04C 2026-10-27 -->
## 2026-10-27 — STEP R2-04C 官方标签合并规则冻结

方案B已由研究者明确选择并冻结：同ID冲突时UAV覆盖车辆，车辆独有和UAV独有对象保留。该规则是implementation-faithful policy，不声称与论文所有文字一致。五帧内存模拟通过，原始YAML未写回；不启动R2-05、GPU或locked_test。

详见 [R2-04C实施记录](../docs/implementation_records/STEP_R2_04C_V2U4REAL_LABEL_MERGE_POLICY.md) 和正式合同 `docs/contracts/PIJWM_V2U4REAL_LABEL_MERGE_POLICY_V1.md`；机器结果 `code/artifacts/audit/v2u4real_r2_04c_20261027/result.json`。
<!-- END V2U4REAL R2-04C -->

<!-- V2U4REAL R2-04B 2026-10-26 -->
## 2026-10-26 — STEP R2-04B 五帧内部几何审计完成

R2-04B 固定五帧20文件身份/读取及官方变换数学检查5/5通过；8次同ID中心距离0.129–1.113代码单位，尺寸跨端存在稳定差异，仅支持有限内部一致性。真实物理对齐NOT_ESTABLISHED；无GPU/locked_test/回放/训练/ICP。

详见 [R2-04B 实施记录](../docs/implementation_records/STEP_R2_04B_V2U4REAL_MULTI_FRAME_COORDINATE_CONSISTENCY.md)；实测以 `code/artifacts/audit/v2u4real_r2_04b_20261026/result.json` 为准。坐标合同已分层记录，但轴向/标定/物理时钟未独立核验；不自动开放R2-05。
<!-- END V2U4REAL R2-04B -->

<!-- V2U4REAL R2-04A 2026-10-26 -->
## 2026-10-26 — STEP R2-04A 单帧数学诊断完成，物理对齐未建立

固定 train 单帧 1752814590.2 的官方 list/list 相对变换及全点正逆/距离检查 PASS；标注仅 official_code_interpretation_only，真实物理对齐 NOT_ESTABLISHED。无 GPU、locked_test、回放或训练。

详见 [R2-04A 实施记录](../docs/implementation_records/STEP_R2_04A_V2U4REAL_SINGLE_FRAME_GEOMETRY.md)；原始证据 `code/artifacts/audit/v2u4real_r2_04a_20261026/result.json`。先前 R2-03 的“未执行真实变换”仅描述其历史时点；本轮新授权只完成有限诊断，没有解除 R2-04 物理验收阻塞。
<!-- END V2U4REAL R2-04A -->

<!-- V2U4REAL R2-03 2026-10-26 -->
## 2026-10-26 — V2U4Real 数据合同核验（总体 BLOCKED）

R2-03 实际检查固定 train 场景的 16 个共同 Ouster 文件键、32 个 PCD/YAML、官方 v1 论文原文（Zotero 附件）和固定版本源码。文件读取 16/16 PASS；文件键连续不等于真实时间连续，YAML/PCD 无物理时钟字段，严格物理配对仍 0。两组车辆 PCD 字节及解码 XYZ 完全重复；坐标/标注合同仍有冲突。R2-04 真实坐标变换准入不满足。详见 [R2-03 实施记录](../docs/implementation_records/STEP_R2_03_V2U4REAL_DATA_CONTRACT_AUDIT.md) 与机器回执；GPU/locked_test 未使用。
<!-- END V2U4REAL R2-03 -->

<!-- V2U4REAL R2-02 2026-10-26 -->
## 2026-10-26 — V2U4Real 完整真实样本准备（总体 BLOCKED）

R2-02 两个固定官方 train 包大小/SHA 通过，提取 16 个发布序列连续共同 Ouster/YAML key（64 文件），读取/结构 PASS；物理时钟/配对误差与标定方向仍 BLOCKED，合格物理配对 0。车辆 PCD 有两组不同 key 的字节重复，原因待核验。无真实变换/回放/训练，GPU/locked_test 未使用。 当前门：研究者审阅时间/标定/重复文件缺口；不自动进入下一任务。

详见 [R2-02 实施记录](../docs/implementation_records/STEP_R2_02_V2U4REAL_COMPLETE_SAMPLES.md)；结论以实际文件和机器审计为准。
<!-- END V2U4REAL R2-02 -->

<!-- V2U4REAL R2-01 2026-10-26 -->
## 2026-10-26 — 真实训练数据与官方资料准备

R2-01 只完成真实数据/官方资料准备的可执行范围：官方 train 包公开可访问，时间/坐标原则及源码调用链有依据；只限量取得 2 个完整真实 PCD，UAV Ouster 可读，车辆 M1 含非有限值被拒绝。没有 YAML，合格连续配对数 0，总状态 BLOCKED；未做变换/回放/信道/服务/训练，GPU/locked_test 未使用。 下一步仅研究者审阅最小场景获取方案（两包合计 1,242,993,095 字节，约 1.16 GiB）或作者小样本方式，不自动扩大下载。

详见 [R2-01 实施记录](../docs/implementation_records/STEP_R2_01_V2U4REAL_DATA_PREPARATION.md)；本条仅作导航，以原始文件、来源和审计为准。
<!-- END V2U4REAL R2-01 -->

<!-- V2U4REAL R1 2026-10-25 -->
## 2026-10-25 — 车—UAV 数据/仿真接口第一轮审计

本轮仅验证 V2U4Real × AirFogSim 的第一轮 CPU 接口。A/B/C/D 总状态 BLOCKED，E NOT_RUN；真实环境中人工绝对轨迹回放、网格、V2I/U2I 数组和固定种子重复的限定检查 PASS。没有真实数据接入验收、检测服务或新世界模型；未用 GPU/训练/locked_test。 本轮授权范围与 1028 笔记正文口径用于本实验；不覆盖下方旧场景的历史 Step 证据。

详见 [STEP_V2U4REAL_AIRFOGSIM_R1.md](../docs/implementation_records/STEP_V2U4REAL_AIRFOGSIM_R1.md)。这些条目只作导航，结论以执行证据为准。
<!-- END V2U4REAL R1 -->


<!-- CONTEXT ROUTING 2026-10-23 -->
## 2026-10-23 — 研究场景切换与项目记忆入口（无代码/实验变更）

方向已切换：当前研究方案的首要依据是只读笔记目录中的 `D:\shen\OB\科研\PKU\PIJWM\PPT\10.23.pptx`（2026-10-23 组会）与 `组会笔记\1021组会.md`（2026-10-21 组会记录）。最新口径仍是**候选**场景（车路协同感知 / 道路车辆目标检测 Problem Formulation），尚无新场景定义文档、代码或获授权的实现 Step。本文件与 01–08 记录的是**旧场景**（AirFogSim 车—无人机网络 + 网络状态世界模型 + 规划器）的实现事实，只作为历史依据，不默认适用于新场景。文件地图、来源优先级、冲突清单与上下文恢复流程见 `docs/PROJECT_MEMORY_AND_SOURCES.md`。本条目不含实验证据，不改变任何既有 Step 结论。

<!-- END CONTEXT ROUTING -->

<!-- STEP6.4N JOINT CLOSURE -->
## 2026-10-12 — STEP 6.4N 联合入口补验完成

补齐隔离 DynamicCandidateDomainV2、Route/Comm/Comp/Mob 整体校验和真实提交、已有 returning 合法资格、Input 零服务活动clock及预测TTI终止返回/硬拒绝。32项v2测试、61项旧v1回归和Gate1–3独立重建PASS。当前最终真实证据为 `code/artifacts/audit/pi_jwm_step6_4n_20261012_v10/`，冻结模型为 `code/artifacts/audit/pi_jwm_step6_4n_20261012_wm_v5/`；较早v5/wm_v4保留为历史。单真实Root/H≤4；参数不变。正式v1仍EXPLICIT_NOOP_ONLY；预测可靠性/重训必要性NOT_ESTABLISHED、正式集成BLOCKED。未用GPU/locked_test/训练/正式搜索/6.4O。下一动作仅研究者审阅本Step。

<!-- STEP6.4N V2 HISTORICAL BEFORE JOINT CLOSURE -->
## 2026-10-12 STEP 6.4N — 隔离动态 Return CPU 机制

STEP 6.4N 的隔离 opt-in v2 CPU 机制已实现：Return 独立活动时钟、真实同隙 Route+RB、首步动作触发官方 Ledger Flow birth、共同 anchor 动态 slot/Graph/zero hidden、冻结 WM H1–H4 和 DynamicScorerV2。正式 v1 Route=EXPLICIT_NOOP_ONLY、旧 Scorer/Grammar/Domain/bridge、checkpoint 与 normalization 保持不变。Task_5 同根四分支 Gate 1 和双候选 Gate 2/3 通过；只是一条真实 root 的机制证据。预测可靠性 NOT_ESTABLISHED，正式 Route 集成 BLOCKED，是否需要重训 NOT_ESTABLISHED。GPU/训练/B512/正式S-CEM/baseline/locked_test/6.4O 均未启动。

原始证据：`code/artifacts/audit/pi_jwm_step6_4n_20261012_v5/`、`code/artifacts/audit/pi_jwm_step6_4n_20261012_wm_v4/`；合同：`docs/contracts/PIJWM_STEP_06_4N_DYNAMIC_RETURN_V2.md`；实施记录：`docs/implementation_records/STEP_06_4N_DYNAMIC_RETURN_V2.md`。唯一建议下一动作：研究者审阅本 Step 的预测误差与正式集成缺口；不自动运行下一阶段。

以下内容为此前记录，不覆盖本轮边界。

---

## 2026-10-10 STEP 6.4J — r29 日志 schema 与独立落盘验收闭环

已统一正式日志字段为 `search_attempt`，修复 SEARCH_INTENT 与全局 attempts 的字段错配。独立验收器从实际落盘 `pilot_attempt.json`、已启动 episode 的 `journal.jsonl`、`episode_receipt.json` 和 `decision_*.json` 重建结果；未启动 episode允许没有日志，已启动 episode缺失/损坏/重复/预算/WM transition计数不一致则 BLOCKED。新增独立 CLI `code/scripts/audit_step6_4j_formal_v1.py`，22项专项测试全部通过，覆盖两 episode 16 步 COMPLETED/0、首轮失败 BLOCKED/1、资格后资源停止 PARTIAL/2、fallback C PARTIAL/2、缺失/重复/损坏日志、预算不匹配和不完整无合法原因。r25真实 CPU AirFogSim证据保留并通过：2 episode、4 次真实 env.step。r29 execution_config_id=`f2b71e6b06b372a21c891a432680663259ef2f5108b0704eff844433b39f9bdc`。
## 2026-10-10 STEP 6.4J — 最终日志与独立验收闭环修复

r28 统一正式日志 schema：所有 SEARCH_INTENT、WM_TRANSITION_ATTEMPT、FINAL_DECISION、decision receipt 和全局 search_attempts 使用 `search_attempt`。`audit_formal_result()` 现在只从落盘的 `pilot_attempt.json`、已启动 episode 的 `journal.jsonl`、`episode_receipt.json` 和 `decision_*.json` 重建结果；未启动 episode可没有日志，已启动 episode缺日志/损坏/重复/预算或序列不一致则 BLOCKED。新增 CLI 独立审计 `code/scripts/audit_step6_4j_formal_v1.py`，13项落盘/退出码测试覆盖 COMPLETED、首轮资格失败、合法 PARTIAL、fallback C、缺失/重复/损坏日志、预算不匹配和未完成无停止原因。r25真实 AirFogSim CPU证据保留：2 episode、4次真实 env.step、独立工程审计 PASS。GPU、正式 Pilot、baseline、Hybrid、locked_test 未运行。
## 2026-10-10 STEP 6.4J — GPU Pilot 停止门修复与 r27 冻结

正式 GPU 分支采用全局一次性停止状态机，首个 B512 决策须完成 CUDA/FP32/batch16/执行身份、512 次独立 WM 转移、scorer 有限性、winner 或冻结 fallback A、真实 env.step 与 fresh observation 验收；失败立即 BLOCKED 且不启动第二 episode。每次真实 transition 调用前先同步 journal 与 attempted-search 记录，失败尝试计入 16 次总预算。600 秒单次规划使用硬中断，不返回 early-best；10200 秒资源门、预算溢出、重复动作/root、NaN/Inf 和异常均受停止门约束。最终结果从两条 episode 的决策 receipt、journal 与尝试记录独立重建：两条各 8 步为 COMPLETED/0；首个资格 PASS 后合法资源终止或协议允许的 fallback C 为 PARTIAL/2；资格/身份/预算/执行异常为 BLOCKED/1。r27 execution_config_id=`c019c075e35f10560f2a059ac8abf94809c8ef5d18b2f2be82585dec76ba3cf2`。r25 同核心真实 CPU 回归为 4 次 env.step、双 episode/fresh roots PASS；GPU、正式 Pilot、baseline、Hybrid、locked_test 未运行。
## 2026-10-10 STEP 6.4J — GPU Pilot 停止门修复与 r26 冻结

正式 GPU 分支已改为全局一次性停止状态机：首个 B512 CUDA 决策必须完成身份、FP32/batch16、512 次独立 WM 转移、有限 scorer、winner/fallback A、真实 env.step 和 fresh observation；任一失败立即 BLOCKED，第二条 episode 不启动。搜索尝试在 Planner 调用前落盘并计入预算；600 秒单次规划、10200 秒实例资源门、重复 receipt/root、NaN/Inf、反馈/History 不一致均失败停止。最终状态由原始 receipt、journal、attempted-search 和 env.step 记录独立重建：COMPLETED=两条各8步；PARTIAL=资格通过后合法资源停止或冻结 fallback C；BLOCKED=资格/身份/预算/执行异常。r26 protocol 已重新冻结，execution_config_id=`bba80a237795e1fd6e03a6c0047005ae182d60b1178c3468c4f235bc5aced922`。r25 同一生产核心 CPU 回归仍为两 episode、4 次真实 env.step、独立审计 PASS；GPU、正式 Pilot、baseline、Hybrid、locked_test 未运行。
<!-- STEP6.4J CURRENT -->
## 2026-10-10 STEP 6.4J — r23 最终 CPU 一致性与部署验收

r23 已重新冻结源码与协议：`execution_config_id=103bca16ef006869fe4da1af5f3402481c5a549ca6166bcd5e15ba9d6906fbfc`。真实 AirFogSim engineering run 两条冻结 episode 各连续 2 次 `env.step`，合计 4 次；每条 2 个不同 fresh root；4 份 decision receipt 均 EXECUTED，History 动作逐字段与实际 indexed action 对齐，真实 post-step outcome 与 capture 对齐，独立审计 PASS。生产轨迹实际有 2 次合法 Comp 写回；Comm 在该冻结样本中为空，非空 Comm+Comp 的实体/任务/RB/CPU 映射由同一生产 helper 的 focused contract test 单独 PASS，未伪造运行数据。r23 protocol/manifest 已准备强制纳入 Git，部署 verifier 对协议、原始输入、checkpoint、normalization 和源码 SHA 全部 PASS。GPU、正式 Pilot、baseline、Hybrid、locked_test 未运行；完成提交同步后 `READY_FOR_GPU_LAUNCH=true`。

2026-10-09 CPU integration gate: r19 real AirFogSim engineering evidence PASS (4 env.step, 2 episodes x 2 steps, distinct fresh roots, no FAIL_CLOSED_C). Final protocol identity is r20 with execution_config_id `84e77de6be95b29cfec76691d7027e12cf311f423c0f57e6e40094a2bc04de5f`. GPU has not run; READY_FOR_GPU_LAUNCH=true, pending researcher start.
## 2026-10-09 STEP 6.4J — GPU Pilot executor revision

The CPU-only executor revision is being completed from the frozen protocol. It
adds the explicit `code/scripts/run_step6_4j_pilot_v1.py` entry point, strict
CUDA/config/namespace gates, atomic per-decision receipts, and real metric
ledger wiring. GPU Pilot results remain `NOT_STARTED`; no GPU search has been
run and `locked_test=false`. The revised protocol identity is generated only
after the executor source hash is frozen.

## 2026-10-09 STEP 6.4J — S-CEM B512 最小真实 GPU Pilot 协议冻结

研究者已授权2条dev_validation源轨迹、每条最多8个决策、search seed6311，最多16次B512；前2轨迹按trajectory_id UTF8 SHA256排序，初始frame取该轨迹静态manifest最早frame，不依据搜索结果。CPU协议与manifest已冻结，Pilot执行身份见 `code/artifacts/protocols/pi_jwm_step6_4j_s_cem_gpu_pilot_v1_20261009/00_protocol.json`，execution_config_id=`31667b891be356017220e205e19a33b1e3aeaf7df8fcc8f11af147061303ddf8`。

配置：S-CEM K4/rho0.2、B512、H4、batch16、RTX3080Ti CUDA FP32、Route NOOP、fallback A一次失败即C、同步暂停仿真。CPU manifest/SHA/测试通过；GPU尚未启动。首个真实CUDA决策是资格门并计入16次，不额外搜索；单次>600秒或实例累计达到10200秒停止新规划，身份/源码/checkpoint/预算/scorer/NaN/重复任务异常立即停Pilot。locked_test=false，正式闭环性能仍NOT_STARTED。下一步是远端精确提交、硬件与依赖只读检查，通过后启动首个批准episode。
<!-- END STEP6.4J CURRENT -->

<!-- STEP6.4I CURRENT -->
## 2026-10-09 STEP 6.4I — Pure-search正式闭环CPU准备

STEP_6_4I=PASS（仅CPU正式闭环准备）；SEARCH_METHOD=S-CEM，K=4/rho=0.2；FINAL_CLOSED_LOOP_BUDGET=512，PLANNER_V1_CLOSED_LOOP_B_WM=512，H=4。研究者本轮明确接受6.4H所见Effort质量损失换取计算节约；B1024保留参考，不声称等价/最优，不冻结hybrid预算。Route=EXPLICIT_NOOP_ONLY；fallback=CURRENT_DOMAIN_A_ELSE_FAIL_CLOSED_C_V1（一次A失败即C，无重试）；同步暂停仿真、非实时。

独立CPU真实S-CEM机制：固定TRAIN anchor0003，engineering-only B64/batch1，两次winner第一步真实执行0.6→0.7→0.8s；每次实际64 unique transitions、13个不同可评分H4。第二root由新真实观测/History/后验重新构建，未复用预测root，模型与TRAIN normalization不变。固定TRAIN anchor0041注入NO_SCOREABLE_H4，canonical fallback A经同桥真实执行4.5→4.6s一次；不是搜索性能结论。74项focused CPU tests通过，覆盖空域、缺字段、bridge/setter/step异常、部分写入、重复决策保护、Return支持与Future Target poison。

CLOSED_LOOP_PRE_FORMAL_READINESS=READY_FOR_PROTOCOL_REVIEW；真实CPU链READY，通用episode组件已测试，live CUDA provider=IMPLEMENTED_NOT_GPU_VERIFIED。正式episode来源/数量/seed/长度、指标分母、timeout及baseline仍待研究者批准；GPU_LAUNCH_AUTHORIZED=false，READY_FOR_GPU_LAUNCH=false。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED；HYBRID_PLANNER=NOT_FROZEN；Stage B=NOT_STARTED/DEFERRED；GPU=NOT_USED；locked_test=false。

证据：docs/implementation_records/STEP_06_4I_PURE_SEARCH_CLOSED_LOOP_PREPARATION.md；docs/contracts/PIJWM_STEP_06_4I_FORMAL_CLOSED_LOOP_PROTOCOL_DRAFT_V1.md；code/artifacts/protocols/pi_jwm_step6_4i_closed_loop_readiness_v1_20261009_r2/15_acceptance.json。唯一下一动作：研究者审阅Protocol Draft，批准最小GPU pilot与首个live CUDA资格检查。本轮停止。以下较早内容均为历史时点，旧pending不覆盖本轮明确接受预算决定。


<!-- END STEP6.4I CURRENT -->

<!-- STEP6.4H ACCEPTED CURRENT -->
## 2026-10-09 STEP 6.4H — S-CEM B512 预算资格完成

STEP_6_4H=PASS；SEARCH_METHOD=S-CEM（K=4,rho=0.2，仅Planner v1 pure-search骨架）。新B512 320/320与修复域6.4G A的S-CEM B1024父320只读严格配对，本地原始结果独立重算、ZIP/逐文件SHA与持久D:备份PASS。两预算均160/320=50% H4可评分、集合完全相同，32/64困难起点保留；前三项N_DDL/A_DDL/J_Delay首差劣化0。B512对B1024为11胜/233平/76负，六类0/0/11/76/73/160，64-anchor整组抽样95% CI=[-0.290625,-0.11875]。差异仅在J_Effort首差：B512更好11、更差76；J_Burden首差0，双方可评分全等73。资格通过不表示整体目标等价；完整字典序比较显示Effort损失。

S_CEM_B512_QUALIFICATION=PASS；RECOMMENDED_CLOSED_LOOP_B_WM=512；FINAL_CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING。B512实际转移163840（名义相同）；不同可评分候选30209 vs 72587。单次内部搜索mean/median为74.548/51.416s vs175.249/126.359s，节省57.46%/59.31%。矩阵总墙钟42613.116s（11h50m12s），含内部搜索23855.506s、加载/setup10899.799s及其余核验/持久化开销，不能用总墙钟冒充单次搜索耗时。

future Return-birth fixed-support限制保留：B512/B1024边界49845/162239，grammar dead-end19882/46621，scorer exception/inconsistency均0。CLOSED_LOOP_PRE_FORMAL_READINESS=READY_FOR_RESEARCHER_BUDGET_DECISION；已有闭环机制与fallback不改变，但FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED、HYBRID_PLANNER=NOT_FROZEN。6.4G Phase B=NOT_STARTED_BY_CONDITIONAL_STOP，原三方法Stage B=NOT_STARTED/DEFERRED；locked_test=false。GPU=RUNNER_STOPPED_NO_FURTHER_USE：原3080Ti CUDA FP32 batch16单runner自然结束，全部备份通过后已告知研究者可以关机，实例电源状态未由本任务确认。唯一下一动作：研究者审阅Effort损失与时间节约，决定最终pure-search闭环预算；不自动启动闭环或其他实验。

证据：code/artifacts/protocols/pi_jwm_step6_4h_s_cem_budget_v1_20261008_r2/{acceptance.json,local_backup_acceptance.json,qualification.json,summary.json,paired.json,objective_components.json,runtime_tradeoff.json,matrix_runtime.json,inventory.json,archive.json}；以下6.4G及更早内容为历史状态。
<!-- END STEP6.4H ACCEPTED CURRENT -->

<!-- STEP6.4G CURRENT -->
## 2026-10-08 STEP 6.4G — 修复域 Phase A 验收与条件硬停止

STEP_6_4G=CONDITIONAL_STOP_AFTER_PHASE_A；Phase T=PASS：新 TRAIN 768/768，S-CEM=(K4,rho0.2)，MH-CEM=(K3,rho0.1)。Phase A=PASS：修复域新 Validation 960/960，三方法各160/320 H4可评分；名义与实际一步转移均983040，scorer exception/inconsistency=0，独立统计、原始结果、ZIP与本地D:SHA验收PASS。冻结选法规则得 SEARCH_METHOD_REQUALIFIED=S-CEM，仅为 Planner v1 pure-search backbone，不是最终 hybrid planner。S-CEM对HRS 110胜/198平/12负，anchor-cluster 95% CI=[0.215625,0.403125]；MH-CEM对HRS 108/199/13，CI=[0.203125,0.39375]；MH-CEM对S-CEM 33/249/38，CI=[-0.065625,0.03125]。因此两个CEM都通过对HRS优势门，MH未通过对S优势门，按原规则选择S；不能据此声称S已被证明显著优于MH。

研究者预注册条件明确要求：新A若未选MH，STOP且不得运行Phase B。故 Phase B=NOT_STARTED_BY_CONDITIONAL_STOP，旧完整Stage B=NOT_STARTED/DEFERRED；新S-CEM闭环预算=RESEARCHER_DECISION_PENDING。旧MH-CEM B512只属historical-under-pre-6.4F-domain的working决定，不移植给新S。FORMAL_SEARCH_REQUALIFICATION=PENDING_RESEARCHER_BUDGET_DECISION；CLOSED_LOOP_PRE_FORMAL_READINESS=BLOCKED_BY_BUDGET_REQUALIFICATION；READY_FOR_FORMAL_CLOSED_LOOP_PROTOCOL=false。FINAL_FALLBACK_POLICY=CURRENT_DOMAIN_A_ELSE_FAIL_CLOSED_C_V1（一次canonical A失败即C，无重试）。32/64 anchors在三方法五seed均不可评分；future Return-birth fixed-support限制保留。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，HYBRID_PLANNER=NOT_FROZEN，locked_test=false。唯一下一动作：研究者审阅新S-CEM选法结果并决定其闭环预算验证方案；本Step停止，不启动B或其他实验。

权威证据：code/artifacts/protocols/pi_jwm_step6_4g_repaired_search_v1_20261004/A/{acceptance.json,local_backup_acceptance.json,selected_method.json,paired.json,summary.json,inventory.json,archive.json}；新结果标签=repaired-domain formal evidence。
<!-- END STEP6.4G CURRENT -->

以下是历史记录；旧调参/选法/预算结果只属于historical-under-pre-6.4F-domain。

---

以下是历史记录；旧调参/选法/预算结果只属于historical-under-pre-6.4F-domain。

---

以下是历史记录；旧调参/选法/预算结果只属于historical-under-pre-6.4F-domain。

---

## 2026-10-04 STEP 6.4F（当前）

STEP_6_4F=PASS；Comm当前资格修复与真实一步机制通过。共同谓词：Task present、offloading/transmitting、未完成，再与唯一合法活跃无线Flow绑定相交。Flow对象不删除，Flow存在不等于可执行。TRAIN4416/Validation1104完整静态前后审计与输入SHA一致；32/64搜索anchors中28/57的根候选域改变。真实TRAIN anchor0041：Task_24（offloading），UAV_1→vehicle_7，RB0/start0/width1，setter与真实无线传输事件一致，4.5→4.6s一次决策步；候选A独立episode、模拟NO_SCOREABLE_H4、同一bridge、无Comm的canonical合法动作亦4.5→4.6s。Future Target poison不改变当前输入/动作。FORMAL_SEARCH_EVIDENCE_REUSE=TARGETED_REQUALIFICATION_REQUIRED：7个Validation起点有覆盖全部H1–H4分支的规则不变量证明，另外57个旧raw无完整候选/预测轨迹，不足以证明winner/ranking不变。最小建议重新验证57×5×3方法B1024=855及57×5 MH B512=285，共1140cases；仅建议，未授权、未执行。旧TRAIN调参28/32根域受影响，不声称历史调参验证新域；K4/rho0.1按本轮研究者指令保持，不自动retune。B512_EVIDENCE_REQUALIFICATION_REQUIRED=true；PLANNER_V1_CLOSED_LOOP_B_WM=512作为研究者working-budget保留。CLOSED_LOOP_PRE_FORMAL_READINESS=READY_FOR_FALLBACK_DECISION仅表示执行机制就绪，不解除搜索证据重新验证门。FINAL_FALLBACK_POLICY=RESEARCHER_DECISION_PENDING；SEARCH_METHOD=MH-CEM pure-search骨架，非最终hybrid。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED；Stage B=NOT_STARTED / DEFERRED；GPU=NOT_USED；locked_test=false。唯一下一动作是研究者审阅旧证据重新验证范围及fallback决定，不自动开跑。

证据：`docs/implementation_records/STEP_06_4F_COMM_ELIGIBILITY_RECONCILIATION.md`；`code/artifacts/protocols/pi_jwm_step6_4f_comm_eligibility_v1_20261004/09_final_acceptance_receipt.json`；`code/artifacts/protocols/pi_jwm_step6_4f_comm_eligibility_v1_20261004/07_formal_search_evidence_reuse_assessment.json`。历史6.4E BLOCKED及旧搜索accepted状态仅在旧定义内保留。

以下为历史状态，旧PASS不代表新资格定义下已经重新验证。

---

## 2026-10-04 STEP 6.4E 预算决定与真实执行阻塞（当前）

STEP_6_4E=BLOCKED，CLOSED_LOOP_PRE_FORMAL_READINESS=BLOCKED。研究者正式冻结 PLANNER_V1_CLOSED_LOOP_B_WM=512，仅 MH-CEM K4/rho0.1 pure-search；B1024保留高预算参考，不声称等价/最优，6.4D后两项目标质量损失仍记录。统一fallback接口CPU合同就绪，33 focused CPU tests通过。真实TRAIN固定anchor0041、t=4.5s的非空Comm Task_1/RB0被执行前安全门拒绝：Domain仍绑定已failed的Task_1/Task_6，无本轮setter或env.step，第二场景未启动，无换动作/样本或科学失败重试。候选A可确定性准备合法当前动作但本轮真实执行未取得；候选B缺独立current behavior offer provider；C无动作终止及空域/缺字段/bridge/setter负路径通过。当前Flow支持与真实task执行条件不一致，Status=Awaiting Researcher Decision；不改Domain/Objective/Return。FINAL_FALLBACK_POLICY=RESEARCHER_DECISION_PENDING，FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，HYBRID_PLANNER=NOT_FROZEN；原Stage B=NOT_STARTED、DEFERRED / NOT_REQUIRED_FOR_CURRENT_MAINLINE；GPU=NOT_USED，locked_test=false。唯一下一动作是研究者审阅并决定一致性修复与复验范围；不自动开跑。

证据：`code/artifacts/protocols/pi_jwm_step6_4e_comm_fallback_v1_20261004/10_pre_formal_readiness_receipt.json`；`docs/implementation_records/STEP_06_4E_BUDGET_COMM_FALLBACK_CLOSURE.md`。以下为历史状态，较早预算待决定或机制PASS不覆盖本轮阻塞。

---

## 2026-10-04 STEP 6.4D 全量B512最终验收（当前）

STEP_6_4D_FULL_COHORT_B512=PASS。完整64 anchors×5 seeds，B512覆盖320/320（48原6.4C结果按SHA引用、272新增），原Stage A B1024父结果320/320身份与SHA通过且未重跑。新增名义/实际独立一步转移139264，完整B512实际163840，B1024参考327680。两预算均160/320可评分H4（50%），六类配对0/0/30/109/21/160合计320，B512对B1024为30胜/181平/109负；64anchor×5seed cluster bootstrap95% CI=[-0.3375,-0.15625]。PRIMARY_OBJECTIVE_DEGRADATION_COUNT=0，前三项N_DDL/A_DDL/J_Delay在双方可评分160对中均相同；首差J_Burden为B512更好1/B1024更好8，J_Effort为29/101，全等21。独特可评分候选15668/33505，B512减少53.24%；内部搜索mean57.641/119.746秒、median43.564/90.506秒，分别节省51.863%/51.866%。两预算困难anchor均32，交集32、差集0；future Return-birth固定支持限制保留，scorer exception/inconsistency=0。新增272总墙钟24692.314秒（6h51m32s），加载/准备开销单列。640raw独立核验、本地D:持久备份、新raw ZIP/SHA归档PASS；旧raw未复制/修改。GPU搜索已硬停止，研究者已在本聊天确认手动关机（Codex未取得UI关机核验）。SEARCH_METHOD仍MH-CEM纯搜索骨架，非最终hybrid冻结。证据支持将B512作为节省计算的预算候选，但完整词典序Objective有损失，不能声称等价、最优或真实闭环性能。CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING，FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，Stage B=NOT_STARTED，locked_test=false。唯一下一动作研究者审阅完整预算取舍并决定预算，不自动执行后续实验。

证据：`code/artifacts/protocols/pi_jwm_step6_4d_full_cohort_b512_v1_20261003/17_independent_acceptance_receipt.json`、`19_archive_acceptance_receipt.json`、`20_formal_runtime_receipt.json`、`21_instance_shutdown_receipt.json`。执行协议commit9b7f50e58d410e012d9b27ed04661e8c88191f2a；分析/文档收口属于后续独立commit，不覆盖历史运行source。

以下均为历史gate；较早RUNNING/未启动表述不是当前状态。

---

## STEP 6.4D GPU运行（当前）

STEP_6_4D_FULL_COHORT_B512=RUNNING（尚未最终验收）。协议提交9b7f50e58d410e012d9b27ed04661e8c88191f2a已push，服务器fetch/ff到该精确commit，tracked clean及source/config/checkpoint/320父结果/48复用SHA核验PASS后才启动。执行身份1c3cd986dbda4559e94fa37013b2d70e96adf85911c44e88cc22cfe3f99fd843；RTX3080Ti CUDA FP32 batch16。正式start2026-10-03T13:38:52.692909+00:00；新增272 B512，旧48按SHA引用，B1024不重跑。进度以09_runtime_status及raw为准；已启用只读SSH/SFTP身份监控、逐case SHA核验与本地D:原子备份，无中途质量结论。监控脚本属于独立部署工具，不进入冻结科学source closure，不改科学运行源码。SEARCH_METHOD仍MH纯搜索骨架；CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING，FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，Stage B=NOT_STARTED，locked_test=false；Return-birth固定支持限制保留。唯一下一动作继续监控至272新case完成，再独立验收与Git收口；不启动B256/环境动作/其他实验。

证据：`code/artifacts/protocols/pi_jwm_step6_4d_full_cohort_b512_v1_20261003/08_launch_acceptance_receipt.json`。以下为历史gate，当前状态以本段和runtime/raw为准。

---

## STEP 6.4D protocol-freeze gate（当前）

STEP 6.4D 仅完整64 anchors×5 seeds的MH-CEM K4/rho0.1、B512扩样。320份B1024父结果身份/归档SHA通过；6.4C既有48份B512全部冻结源码字节、算法/运行身份和参数摘要一致，REUSE_VALID=true，按SHA引用、不复制不重跑。只新增272 cases，名义139264转移。Protocol/manifest/config已冻结，CPU预检PASS；正式GPU尚未启动，覆盖48/320，不是最终PASS。GPU3080Ti只读可达空闲；须先commit+push协议，服务器fetch并fast-forward精确协议commit、tracked clean/source/config/checkpoint全PASS才启动。首差分量N_DDL/A_DDL/J_Delay/J_Burden/J_Effort/all_equal及主目标损失预注册；64 anchor clusters×5seed bootstrap10000/seed6316。SEARCH_METHOD仍MH纯搜索骨架；CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING，FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，Stage B=NOT_STARTED，locked_test=false；Return-birth固定支持限制保留。唯一下一动作提交并同步协议后执行剩余B512，不运行B256/B1024/环境动作。

证据：`docs/implementation_records/STEP_06_4D_FULL_COHORT_MH_B512.md`；`code/artifacts/protocols/pi_jwm_step6_4d_full_cohort_b512_v1_20261003/07_cpu_preflight_receipt.json`。以下为历史记录。

---

## 2026-10-03 STEP 6.4C 预算校准验收（当前）

STEP_6_4C_BUDGET_CALIBRATION=PASS。静态预注册16 anchors×3 seeds，MH-CEM K4/rho0.1，B256/B512新增96/96，48份配对B1024身份SHA通过且未重跑；新GPU名义/实际独立一步转移36864。三预算各30/48 H4可评分（62.5%）。256vs1024=1胜/19平/28负；512vs1024=7/22/19；256vs512=1/21/26；每组六类合计48。逐case去重可评分候选1263/2850/6060；内部搜索median20.133/42.342/88.436秒，mean31.140/62.955/134.232秒，低预算平均耗时减少76.802%/53.100%。总墙钟7800.804秒（2h10m），其中内部搜索4516.527秒，加载准备等3284.277秒另列。独立raw验收、144文件inventory及ZIP/SHA PASS，原raw目录保留在D:。6 anchors×3 seeds三预算均无可评分H4；future Return-birth fixed-support limitation保留；scorer exception=0。前三项最佳objective逐对一致，排序差异在J_Burden/J_Effort（额外分项只作exploratory diagnostic）。建议另预注册64×5 MH-only扩样，属于NEW RESEARCH PROPOSAL，不自动运行。SEARCH_METHOD仍MH纯搜索骨架；CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING，FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，FINAL_FALLBACK_POLICY=NOT_FROZEN，HYBRID_PLANNER=NOT_FROZEN，Stage B=NOT_STARTED，locked_test=false。GPU搜索和监控已结束。唯一下一动作研究者审阅并决定预算或是否另授权扩样。

证据：`code/artifacts/protocols/pi_jwm_step6_4c_mh_budget_calibration_v1_20261003/24_independent_raw_acceptance_receipt.json`、`26_archive_acceptance_receipt.json`、`27_tradeoff_and_return_boundary_observation.json`。以下为历史gate，其中RUNNING不是当前状态。

---

## 2026-10-03 STEP 6.4C 已正式启动（当前）

STEP_6_4C_BUDGET_CALIBRATION=RUNNING（未最终验收）。仅静态分层16 anchors×seeds6311/6312/6313，MH-CEM K4/rho0.1，B256→B512共96 cases；48份B1024参考SHA身份PASS，未重跑。启动提交c3c1f34e4b41b690333c77e8333265a01c69b474，执行身份0973bbf43d3531175b1c5a2bba62bd360833acddebda277511d6af13df37204a；RTX3080Ti CUDA FP32 batch16。旧07从未运行，07b绑定Git LF规范字节，tracked clean/source identity gate同时PASS。逐case原子写入并在本地D:按SHA备份；当前进度以09_runtime_status.json及原始结果为准，部分结果不作预算结论。CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING；SEARCH_METHOD仍MH纯搜索骨架；FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，Stage B=NOT_STARTED，locked_test=false。唯一下一动作继续监控与备份至96完成并独立验收；不启动其他实验。

启动证据：`code/artifacts/protocols/pi_jwm_step6_4c_mh_budget_calibration_v1_20261003/23_launch_acceptance_receipt.json`。以下为历史gate，不能当作当前状态。

---

## 2026-10-03 STEP 6.4C 预算校准预注册（当前）

STEP 6.4C 已获授权并完成预算校准预注册和 CPU 预检。只用运行前静态分层：7层配额3/3/2/2/2/2/2，SHA256(sample_id)排序选16 anchors，seeds6311/6312/6313，MH-CEM K4/rho0.1，新增B256→B512共96 cases；48份B1024父级raw身份与归档SHA通过，未重跑。3080Ti可达且checkpoint正确，远端仍是旧StageA代码，必须同步本轮已提交源码并重新核验身份后才能启动。当前0/96，不是校准结果PASS。SEARCH_METHOD仍MH纯搜索骨架；CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING；FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，Stage B=NOT_STARTED，locked_test=false。

证据：`docs/implementation_records/STEP_06_4C_MH_BUDGET_CALIBRATION.md`；`code/artifacts/protocols/pi_jwm_step6_4c_mh_budget_calibration_v1_20261003/08_cpu_preflight_receipt.json`。

---

## 2026-10-03 STEP 6.4B 最小闭环真实反馈验收（当前）

STEP_6_4B=PASS，TWO_CYCLE_REAL_FEEDBACK_SMOKE=PASS，CLOSED_LOOP_MECHANISM_READINESS=PASS。固定TRAIN fixture、MH-CEM K4/rho0.1、CPU FP32 batch1、B64：仅执行首轮winner第一动作，仿真0.6→0.7秒，真实新观测重建state/graph/current posterior并完成第二次规划；下一轮root不是上一轮预测。两轮各64独特转移（合计128）；另保留一次动作执行前回执异常的64次尝试，实际总计192。live tensor/deadline、旧搜索不变性、防未来泄漏及参数/归一化不变全部PASS。SEARCH_METHOD=MH-CEM仍仅pure-search backbone；READY_FOR_BUDGET_CALIBRATION=true只是机制就绪，不是运行授权。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，FINAL_FALLBACK_POLICY=NOT_FROZEN，HYBRID_PLANNER=NOT_FROZEN；future Return-birth fixed-support limitation保持。Stage B=NOT_STARTED，GPU=NOT_USED，locked_test=false。唯一下一动作是研究者审阅并单独授权预算校准协议，不自动运行。

记录：`docs/implementation_records/STEP_06_4B_MINIMAL_CLOSED_LOOP_TWO_CYCLE_SMOKE.md`；独立验收：`code/artifacts/protocols/pi_jwm_step6_4b_two_cycle_smoke_v1_20261003/13_final_acceptance.json`；合同：`docs/contracts/PIJWM_STEP_06_4B_LIVE_CLOSED_LOOP_SMOKE_V1.md`。以下为历史记录，其中“当前”仅表示记录时点。

---

## 2026-10-03 STEP 6.4A 闭环前就绪审计（当前）

STEP 6.4A审计完成（审计证据PASS），CLOSED_LOOP_READINESS=BLOCKED。SEARCH_METHOD=MH-CEM仍只为pure-search backbone，非最终hybrid。局部链路7 IMPLEMENTED/3 PARTIAL/5 MISSING；缺live history-only输入/belief/sidecar、winner动作序列/首动作及真实ID执行桥、研究者fallback和latency决定、两轮真实反馈MH证据。MH B1024搜索median90.506/P90 204.916/P95 284.152/max421.701秒；仿真slot0.1秒不是墙钟deadline，DECISION_LATENCY_REQUIREMENT=UNRESOLVED，尚无在线执行证据。Stage B用途由研究者冻结为online-budget trade-off，不能重选算法；A约30.46–41.85h、B NEW PROPOSAL约10.26–14.06h、C NEW PROPOSAL约1.54–2.11h，仅成本情景。4090_MIGRATION_NOT_YET_JUSTIFIED。Stage B=NOT_STARTED，GPU=NOT_USED，locked_test=false。唯一下一动作研究者确定fallback及decision latency模式，再授权最小接口集成；不自动运行实验。



记录：`docs/implementation_records/STEP_06_4A_CLOSED_LOOP_READINESS_STAGE_B_PURPOSE_FREEZE.md`；机器审计：`code/artifacts/protocols/pi_jwm_step6_4a_readiness_v1_20261003/06_go_no_go_receipt.json`。下方为历史状态，不能用Stage A PASS替代闭环readiness。

---

## 2026-10-03 STEP 6.3D Stage A 最终验收（当前）

STEP_6_3D_VALIDATION_STAGE_A=PASS：960/960 原始结果完成并独立验身份、选法、配对统计及 SHA 归档；名义/实际一步转移均983,040。冻结规则选择 SEARCH_METHOD=MH-CEM，仅表示 Planner v1 structured-search backbone / pure-search baseline，不是最终 hybrid PI-JWM planner 冻结。三方法各160/320可评分H4（50%）；MH 对 S 为78胜/198平/44负，anchor-cluster 95% CI=[0.03125,0.184375]。正式运行40.6074小时、23.6410 cases/hour；GPU RTX3080Ti/CUDA/FP32/batch16 已硬停止。Stage B=NOT_STARTED，locked_test=false。future Return-birth 固定支持限制保留；无未解决执行阻塞。唯一下一动作是研究者审阅本次结果，禁止自动扩展实验。

实施记录：`docs/implementation_records/STEP_06_3D_FORMAL_VALIDATION_STAGE_A.md`；独立验收：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/13_stage_a_acceptance_receipt.json`；归档 SHA：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/14_stage_a_archive_sha_manifest.json`。本机 D: 保留960 raw和ZIP，远端原始结果保留；Git仅保存小型证据。

---

以下均为历史记录；RUNNING / NOT_SELECTED 等较早状态不代表当前验收状态。

## 2026-10-02 17:23 Stage A 过半运行快照（非最终验收）

515/960（53.6%）完成结果已独立验身份并逐文件SHA备份至本机D:，实际独特一步转移527,360；覆盖35锚点，315个已完成case找到可评分H4。未发现重复/错误执行身份、source drift、NaN/Inf或scorer exception。GPU仍为RTX3080Ti/CUDA/FP32/batch16，原runner持续运行，约21.9小时、23.53 cases/hour，预计还需约19小时，仅资源规划估算。Stage A=RUNNING，SEARCH_METHOD=NOT_SELECTED，Stage B=NOT_STARTED，locked_test=false；Return-birth限制保留，无新增阻塞。唯一下一动作继续监控/备份至960完成，再独立统计验收并停止。部分有序结果不得用于提前选择方法或宣称优势。

证据：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/snapshots/health_20261002T092315Z.json`。下方为较早快照。

## 2026-10-02 Stage A 运行监控快照（非最终验收）

08:25北京时间已独立检查并逐文件SHA备份288/960 cases（30%），实际独特一步转移294,912；覆盖20个锚点，已有150个case找到可评分H4，因此未观察到全矩阵系统性零H4。没有重复/错误执行身份、NaN/Inf或评分器异常。约12.98小时、22.26 cases/hour，预计剩余约30.1小时，仅运行规划估算。源码与RTX3080Ti/CUDA/FP32/batch16身份保持冻结；Stage A仍RUNNING，SEARCH_METHOD=NOT_SELECTED，Stage B=NOT_STARTED，locked_test=false。无新增阻塞；唯一下一动作继续监控和持久备份至960完成，再独立验收并停止。

机器证据：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/snapshots/health_20261002T002545Z.json`；raw/inventory保留本机D:，远端原始结果保留。该快照不可用于提前选择方法或宣称性能优势。

## 2026-10-01 STEP 6.3D FORMAL VALIDATION STAGE A（当前运行）

研究者已单独授权并启动 Formal Validation Stage A（仅 B1024）：64锚点×5 seeds×3方法=960 cases，名义预算983,040。2026-10-01北京时间19:26在RTX3080Ti/CUDA/FP32/batch16启动，启动前源码/768 TRAIN/771文件SHA/64锚点/checkpoint/执行身份全部PASS，Validation起点0。首批2个case已通过身份检查并持久备份；这是运行快照，不是最终效果结论。STEP_6_3D_VALIDATION_STAGE_A=RUNNING，VALIDATION_COMPARISON=RUNNING，SEARCH_METHOD=NOT_SELECTED，Stage B=NOT_STARTED，locked_test=false；future Return-birth限制保留。唯一下一动作是监控并备份Stage A，960完成后独立验收并停止。选择范围仅Planner v1 structured-search backbone/pure-search baseline，不是最终hybrid planner冻结。

记录：`docs/implementation_records/STEP_06_3D_FORMAL_VALIDATION_STAGE_A.md`；启动前机器收据：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/01_launch_preflight_receipt.json`；动态监控与本地备份在该运行目录。下方均为较早阶段快照，关于未授权/Validation0的表述不能代表当前运行。

## 2026-10-01 STEP 6.3D PRE-VALIDATION BLOCKER CLOSURE（当前）

PRE_VALIDATION_BLOCKER_CLOSURE=PASS，PRE_VALIDATION_AUDIT=PASS，VALIDATION_GO。研究者已明确CEM更新门统计当前轮实际完成的不同可评分四步候选；历史重采样可计入，retained-only不计入，原solver无改动。runner已分primary/diagnostic，1024完成后硬停止，256/512另行授权；六类配对统计及Return/scorer诊断完整。旧TRAIN 768 raw/log/05/06及原执行身份保持，TRAIN_REUSE_VALID=true、TRAIN_RERUN_REQUIRED=false，两种CEM仍(4,0.1)。新3080Ti Validation身份单独冻结。VALIDATION_RESULT_COUNT=0，VALIDATION_COMPARISON=NOT_STARTED，SEARCH_METHOD=NOT_SELECTED，locked_test=false；future Return-birth限制保留。唯一下一动作是研究者审阅并单独授权Stage A；本次不启动GPU或Validation。

入口：`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_BLOCKER_CLOSURE.md`；机器验收：`code/artifacts/protocols/pi_jwm_step6_3d_pre_validation_blocker_closure_v1_20261001/08_final_pre_validation_acceptance.json`。下方为较早快照，原B1/B2阻塞已关闭。

## 2026-10-01 STEP 6.3D PRE-VALIDATION AUDIT（当前）

STEP 6.3D Validation 前审计完成：PRE_VALIDATION_AUDIT=BLOCKED、VALIDATION_NO_GO。数学、预算/缓存、batch16四步可完成性、随机/顺序独立性及统计 oracle 通过；CEM 旧候选重放触发更新的“newly”定义待研究者确认，runner 缺六类配对/Return/scorer 汇总与 Stage A 停止门。TRAIN MH-vs-S=26胜/58平/12负，仅诊断。TRAIN closure PASS 和两种 (4,0.1) 配置保留；Validation=0、SEARCH_METHOD=NOT_SELECTED、locked_test=false，future Return birth 限制不变。唯一下一动作是明确语义并授权必要修补后再审计；本次不启动 GPU/Validation。

记录：`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_SCIENTIFIC_IMPLEMENTATION_AUDIT.md`；机器验收：`code/artifacts/protocols/pi_jwm_step6_3d_pre_validation_audit_v1_20261001/09_pre_validation_audit_receipt.json`。下方均为较早记录。

## 2026-10-01 STEP 6.3D FORMAL TRAIN TUNING CLOSURE（当前）

`STEP_6_3D_FORMAL_TRAIN_TUNING_CLOSURE=PASS`：RTX 3080 Ti 上正式 TRAIN-only 搜索调参 768/768 份原始结果已逐份验身份、SHA 归档并独立重算选参。名义和实际 World Model 一步转移均为 393,216；S-CEM、MH-CEM 分别冻结 `(K=4,rho=0.1)`。所有八组参数各 48/96 次找到可评分 H4；16/32 锚点始终未找到。future Return birth 固定支持限制保留，`H4_SEARCH_COMPARISON_READINESS=SUPPORTED_WITH_MODEL_OBJECTIVE_SUPPORT_LIMITATION`。这只是 TRAIN 选参，不是方法优劣或系统性能结论。`VALIDATION_COMPARISON=NOT_STARTED`、`SEARCH_METHOD=NOT_SELECTED`、`locked_test=false`。原始结果、日志、收据和本机归档 SHA 见 `code/artifacts/protocols/pi_jwm_step6_3d_fixed_budget_search_v1_20260929/`；说明见 `docs/implementation_records/STEP_06_3D_FORMAL_TRAIN_TUNING_CLOSURE.md`。下方段落均为较早快照。

## 2026-09-30 STEP 6.3D-GPU-EXECUTION 当前状态

`STEP_6_3D_GPU_EXECUTION=PASS`：RTX 4090 24GB 上冻结 checkpoint 的 FP32 CPU/GPU 单步与 H4 离散等价通过，测试 batch 1/4/8/16/32/64/128/256；batch 128/256 正式吞吐探测 OOM。推荐不分桶 batch=32，稳定中位数约 12.71 unique transitions/s、峰值约 2.03 GiB，约 13.19x CPU batch8；完整 2,113,536 transitions 理论约 46.2 小时。未运行正式 TRAIN tuning、Validation comparison、方法选择、训练、闭环或 `locked_test`。收据见 `code/artifacts/protocols/pi_jwm_step6_3d_gpu_execution_v1_20260930/`。

# PI-JWM Current State Snapshot

## 2026-09-30 STEP 6.3D-PREFLIGHT-PATCH 当前关口

`STEP_6_3D_PREFLIGHT_PATCH=PASS` 只表示样本输入与 CPU 批量执行路径就绪。旧 32 TRAIN / 64 Validation 锚点中 3/5 个零 Objective cohort 已按原分层/哈希静态替换，修正后 32/64 全部候选域非空、cohort>0；8 个新 deadline sidecar 精确对齐。固定 TRAIN-only HRS seed6391/B_WM64 诊断：16/32 锚点找到可评分 H4，16/32 未找到，275 条不可评分完整 H4 均有 future Return birth 支持边界。CPU batch 1/4/8/16 一步与 H4 串行等价。`H4_SEARCH_COMPARISON_READINESS=SUPPORTED_WITH_MODEL_OBJECTIVE_SUPPORT_LIMITATION`：16/16 分布不满足“多数可评分”，研究者已确认 future Return birth 是固定支持边界限制；正式 6.3D 可以继续，H4 scoreable success rate 单独报告。正式 TRAIN tuning/Validation 方法比较未运行，方法未选；GPU 执行路径已闭合，未访问 `locked_test`、训练或闭环。详见 `docs/implementation_records/STEP_06_3D_PREFLIGHT_PATCH_OBJECTIVE_H4_BATCH.md` 和 `code/artifacts/protocols/pi_jwm_step6_3d_fixed_budget_search_v1_20260929/25_preflight_patch_acceptance.json`；下方 6.3D 段落是补丁前状态。

## 2026-09-29 STEP 6.3D 进行中

研究者已冻结 HRS、S-CEM、MH-CEM 的同域同预算 H4 方法比较；本机仅使用 CPU。TRAIN 32、Validation 64 个非空 anchor 的确定性清单与 96/96 对齐的因果 deadline sidecar 已建立；三种方法共享结构化 proposal / CandidateDomain / 一步 World Model 转移 / 6.2B 字典序 Objective 的代码与 9/9 CPU 定向测试已通过。真实模型探针和首条 B_WM=512 TRAIN solve 均未取得该单锚点的 H4 可评分候选。完整 TRAIN tuning 与 Validation 三预算比较尚未完成，`STEP_6_3D=IN_PROGRESS`、`SEARCH_METHOD=NOT_SELECTED`。正式矩阵总预算约 211 万次独特一步转移，本机探针推算数周串行 CPU；此推算仅为资源安排。未用 GPU、`locked_test`、训练或闭环。详见 STEP 6.3D 实施记录与源码；旧条目为此前 Step 的历史状态。

## 2026-09-29 STEP 6.3B/6.3C-PATCH 当前状态

研究者已明确批准 Comm 在当前已有无线 Flow 唯一可绑定 Task 中选择子集，并按 TRAIN 对应通信结构已见的选中任务数准入；原全部覆盖要求已取消。4416 TRAIN H1 投影把 728 条依赖同决策 offload Route 的历史 Comm 行逐条排除，任务数量拒绝为 0；结构准入 4045/4416，语义字段 3920 通过，125 个 Comp 数值差异和未见结构残余保留。TRAIN/Validation 静态空域为 14/4416、6/1104。验收、回归、索引和 Git 收口已完成，等待研究者审阅。没有运行 GPU、训练、baseline、闭环或 `locked_test`；不进入 6.3D。

## 2026-09-29 STEP 6.3C — 当前状态

`STEP_6_3C=PASS`。已实现唯一的 search-independent `CandidateDomain`、lazy/symbolic canonical candidate counting、共享 `SearchNode` 与 `B_WM` budget/cache contract，以及复用 STEP 6.1 frozen World Model 的 one-step primitive。Formal TRAIN 4416 个 anchor 的静态审计完成；1935 个空域按冻结 TRAIN joint-support/causal Comp 规则记录为无正式候选，不做自动 horizon backoff。Validation 1104 个 anchor 仅作 descriptive audit，未改变 TRAIN catalog 或 policy。固定非锁定 validation anchor 的 H1-H4 interleaved smoke 与既有 6.1 预绑定 rollout 指纹和数值完全一致，4 次 transition、无 cache hit、无 dead-end。该 PASS 只表示候选域/搜索协议/可行性证据闭合，不表示任何 optimizer、候选质量、H4 可行率或闭环性能；未执行 Random/CEM/Beam/Learned Proposal、ranking、baseline、GPU、training、locked_test。

## 2026-09-29 STEP 6.3B — 当前状态

`STEP_6_3B=PASS`（仅 CPU 候选语法/支持标签/准入合同）。研究者已冻结 Planner v1 的结构化候选语法与支持准入：Route 显式空；Comm 按当前无线 Flow/关系绑定、允许同 Task 多 row、每 row 为 TRAIN 观察到的循环连续 RB block；Comp 在当前 computing/Exec 关系上逐时隙重建 CPU base，并用全局 alpha `{0.5,0.75,1.0}`；Mob 正式池只允许所有在场 UAV 共享一个 profile。每一步的 Comm–Comp–Mob 粗粒度联合结构必须在 Formal TRAIN 251 种观察签名中；未见联合组合留作未来消融。时间序列观察性只作标签，不作硬门槛。`H_sup` 需实际 rollout 后由既有 scorer 判定。见 STEP 6.3B 合同、实施记录和机器收据。此处的语法闭合不等于已选优化器、候选质量或闭环性能；GPU、训练、`locked_test`、baseline 均未执行。

## 2026-09-28 STEP 6.3A — 当前状态

`STEP_6_3A=PASS`：CPU-only support audit measured Formal TRAIN Comm/Comp/Mob,
their joint/temporal structure and bounded search-space illustrations. Comp
base allocation is causally reproducible with the existing CPU inner rule and
observed global alpha `{0.5,0.75,1.0}`. Comm widths are 1/2/3 over RB IDs 0–49;
two-UAV mobility was observed as shared-profile joint actions. Independent
family factorization is `NOT_SUPPORTED`. Evidence-based recommendation is to
study support-constrained structured/conditional search; no method is frozen
or implemented. Validation was descriptive only. No candidate ranking,
optimizer, World Model rollout, GPU, Formal model training, baseline, closed loop or
`locked_test` was used. See the STEP 6.3A implementation record and receipts.

Verification note: the full repository unittest command was not clean (1993
tests: 34 errors and one historical receipt mismatch). It also executed
synthetic CPU trainer tests outside this Step's audit-only scope; no Formal
training, checkpoint/data write, GPU or `locked_test` occurred. The exact scope
deviation is recorded in the STEP 6.3A implementation record.

## 2026-09-28 STEP 6.2B-PATCH — 当前状态

研究者已冻结 `PLANNER_V1_ROUTE_POLICY=EXPLICIT_NOOP_ONLY`：Planner v1 每个 horizon 的 Route family 必须为空，实际优化动作族为 Comm/Comp/Mob。pending、已有 Flow 同路径、多跳及改目的地的非空 Route 都在准入层拒绝，4.4/learned Route/checkpoint 未改。冻结 best.pt 的非锁定 validation anchor 上两个合法 H1–H4 候选经 CPU rollout 与五项 scorer 均有限，Route 编译为缺席哨兵；选定 anchor 的 Comm 分母仍为 50 个全局 RB ID（不是 242 条关系行）。`STEP_6_2B=PASS` 只表示 Objective scorer 与严格字典序比较器通过 CPU 合同验收；`CANDIDATE_METHOD_SELECTION=RESEARCH_PENDING`，`CLOSED_LOOP_READINESS=NOT_READY`，无性能结论。GPU、`locked_test`、训练、baseline 未执行。证据：`docs/implementation_records/STEP_06_2B_PATCH_ROUTE_NOOP_CLOSURE.md` 与 `code/artifacts/protocols/pi_jwm_step6_2b_patch_route_noop_v1_20260928/`。下一动作仅为研究者审阅本 Step；后续方法另行授权。

## 2026-09-28 STEP 6.2B — 历史阻塞关口

`STEP_6_2B=BLOCKED_ON_OBJECTIVE_SEMANTICS`。五项 Objective scorer 和严格字典序比较器已实现，CPU 合同测试与一个非锁定 validation anchor 的冻结 checkpoint H1–H4 集成通过；但尚不能宣称 6.2B 验收 PASS。当前 single-hop gate 允许 pending/no-current-Flow Route，正式 adapter 却映射为 `flow_index=-1`，4.4 不创建 Flow；Objective 合同只定义未来 Return birth 的 `H_sup`，未定义该 pending Route 的评分支持范围。scorer 已拒绝静默评分此类 trace。同路径 existing-Flow Route 还会在 hop 完成前改 Task-Agent Host，需与 frozen holder 语义核对。研究者尚未决定处理方式；Route 域和 4.4 本 Step 未改。Comm effort 分母已从误数通信关系行修为当前有效的全局 RB ID 数；选定 anchor 从 242 修为 50，旧 receipt 保持历史原值。best.pt SHA 不变；未用 GPU、locked_test、训练、baseline 或闭环。下一动作仅为研究者裁决上述两个 Route 语义冲突，随后再重算 6.2B acceptance。证据见 `docs/implementation_records/STEP_06_2B_PLANNER_OBJECTIVE_SCORER_AND_COMPARATOR.md` 和 `code/artifacts/protocols/pi_jwm_step6_2b_objective_scorer_v1_20260928/`。

## 2026-09-28 STEP 6.2A-CLOSURE — 历史关口

研究者正式接受 no-retrain salvage：原 `best.pt` 继续作为 `FORMAL_BEST_CHECKPOINT`，SHA-256=`941ee94131d406de914a79aeda43e929c92727631263d85221615422146a32c9`；不重训。形式 train/validation multi-hop coverage 均为 0，54 个 overlap windows 的 H1–H4 state/graph/prior/Motion/CSI legacy 与 patched 完全相同；这不构成 multi-hop 性能证明。旧 `LVal=0.07431338784170399` 仍是原 accepted run 观测，patched full validation 未执行。

Planner v1 Route 保持启用，但冻结为 `FORMAL_DATASET_SINGLE_HOP_SUPPORT_V1`：每个实际 Route path 长度为 1，节点必须是已有 Flow 的 frozen logical destination；multi-hop 规则代码保留，移出 Planner v1，留待扩展/消融。Objective 保持 `(N_DDL,A_DDL,J_Delay,J_Burden,J_Effort)` 字典序，单跳 `B_Tx=R_hop`。当前 `STEP_6_2B_READINESS=READY_FOR_SINGLE_HOP_SCORER_IMPLEMENTATION`，仅允许后续 scorer/comparator 实现与 CPU 合同测试；`CLOSED_LOOP_READINESS=NOT_READY`、`CANDIDATE_METHOD_SELECTION=RESEARCH_PENDING`。未开始 scorer、ranking、baseline、GPU、locked_test 或闭环。任何未来正式训练前必须 `CROSS_LAYER_RULE_SEMANTICS_GATE=PASS`。本 Step 收据和记录见 `code/artifacts/protocols/pi_jwm_step6_2a_closure_single_hop_v1_20260928/` 与 `docs/implementation_records/STEP_06_2A_CLOSURE_NO_RETRAIN_SINGLE_HOP_PLANNER_V1.md`。

## 2026-09-28 STEP 6.2A-ROUTE-RECOVERY — 历史关口

4.2C-B/C destination-list route semantics are now implemented in 4.4 deterministic intermediate-hop advancement. Same-destination Route uses rule-side full-path metadata and does not alter the frozen 11 learned action tensors. Real two-hop Raw → Tensor → Graph/State → rule tests and a 113-test cross-layer semantics gate pass. The frozen best checkpoint strict-loads unchanged: SHA-256 `941ee94131d406de914a79aeda43e929c92727631263d85221615422146a32c9`, parameter digest unchanged. Full Formal Dataset static audit: 4416 train/1104 validation, route width 1 throughout, zero multi-hop rows; paired legacy/patched CPU rollout on 38 train + 16 validation overlap windows is exactly invariant H1–H4. Full patched validation is `NOT_EXECUTED_REQUIRES_SEPARATE_RUNTIME_AUTHORIZATION`. `CHECKPOINT_NO_RETRAIN_SALVAGE=SUPPORTED_WITH_LIMITATIONS`; no retraining decision is made. GPU, optimizer, `locked_test`, 6.2B, scorer, ranking, baseline and closed loop remain closed. Receipts: `code/artifacts/protocols/pi_jwm_step6_2a_route_recovery_v1_20260928/`. Next action: researcher review after Git push.

`STEP_6_2B_READINESS=BLOCKED`。补丁已证实 4.2C-B/C 当前 Flow Ledger 保存端到端剩余量，旧 4.2B“无法恢复”是历史事实。一个非锁定 Formal Validation anchor 的真实 deadline 已通过同种子/配置/动作前缀/当前状态的重放精确对齐，Task ID 与模型槽位一致；Formal Raw 本就含返回数据大小，但实际是否需要 Return 还取决于预测计算节点与返回目的地。研究者已删除 Route effort、Priority prerequisite，冻结业务主吞吐为 E2E useful，all-hop service 仅诊断。新的 Planner-only side-state 不进训练模型。

原 route mismatch blocker 已由 STEP 6.2A-ROUTE-RECOVERY 修复；旧段落仅保留为历史记录。当前边界是 Formal Dataset 没有多跳/完整 reroute 激活，因此正式性能影响尚未被数据覆盖。未开始 scorer、6.2B、候选排序、baseline、GPU、`locked_test` 或闭环。唯一下一动作：研究者审阅本 Step 的有限 salvage 证据。

## 2026-09-28 STEP 6.2A — Objective Source Audit

`PLANNER_OBJECTIVE_SOURCE_AUDIT=PASS_WITH_READINESS_BLOCKERS`，`STEP_6_2B_READINESS=BLOCKED`。6.2A 核对了 deadline/lifecycle、Task cohort、multi-hop Flow、compute、support、throughput、effort、energy/priority 等来源，并冻结了 objective 与 baseline metric 接口定义；没有实现 scorer、candidate ranking 或 winner selection。AirFogSim/Observer 有 deadline 等来源，但 Formal Raw 到 Planner 未暴露完整 causal side-state；跨 hop `B_Tx` 和 Route effort denominator 也未闭合。证据见 `docs/implementation_records/STEP_06_2A_PLANNER_OBJECTIVE_SOURCE_SEMANTICS_AUDIT.md` 和 `code/artifacts/protocols/pi_jwm_step6_2a_planner_objective_semantics_audit_v1_20260928/`。GPU、`locked_test`、baseline、MPC、closed-loop 均未执行。下一步须研究者审阅 blocker 并单独授权；不自动开始 6.2B。

## 2026-09-28 STEP 6.1 正式训练模型候选推演预检

`TRAINED_WORLD_MODEL_CANDIDATE_ROLLOUT=PASS`（以最新机器 receipt 为准）：从同一个正式 validation 当前样本及同一 Encoder/当前 posterior latent 出发，四类合法当前因果动作分别完成 H1–H4 逐步编译和 prior-only 递归 World Model 推演；动作注入、对应潜变量、规则状态更新、串行/批量一致性与三组配对随机种子诊断通过。正式 `best.pt` SHA 精确匹配且参数未改变。证据见 `docs/implementation_records/STEP_06_1_TRAINED_WORLD_MODEL_CANDIDATE_ROLLOUT_PREFLIGHT.md` 和 `code/artifacts/protocols/pi_jwm_step6_1_trained_candidate_rollout_preflight_v1_20260928/`。这是单 validation anchor 的 CPU 机制验收；没有候选优劣、预测质量或闭环性能结论。`MPC_OBJECTIVE=NOT_STARTED`、`CANDIDATE_METHOD_SELECTION=RESEARCH_PENDING`、`CLOSED_LOOP=NOT_STARTED`；baseline、GPU、locked_test 均未执行。唯一下一动作：研究者审阅 Step 6.1 的机制与边界，决定是否单独授权下一研究 Step。

## 2026-09-28 STEP 5.6C 正式训练最终验收

`STEP 5.6B=COMPLETE`：正式 run `pi_jwm_formal_train_v1_seed5601_20260924T112424Z` 的本地日志严格有 5520 步和 1104/2208/3312/4416/5520 五次完整 1104-window prior-only validation，无 NaN/Inf 或失败凭证。第 5520 步是严格最低 `L_Val=0.07431338784170399`；`best.pt` 和 `latest.pt` 均记录该最终步，428 个模型张量完全相同。CPU 单 validation window H1–H4 checkpoint reload/推理通过。`FORMAL_BEST_CHECKPOINT=FROZEN`，best SHA-256=`941ee94131d406de914a79aeda43e929c92727631263d85221615422146a32c9`。训练源码 SHA=`6e15ec2da0e3a6e0561dc821d0aaef90696a2387`，当前 main 的后续提交不改变训练身份。机器回执、五次全部分 horizon 指标和本地文件 SHA 见 `code/artifacts/manifests/pi_jwm_step5_6c_final_acceptance_20260928/`；checkpoint 字节在 local-only `code/artifacts/formal_training/`。这是 **Formal Validation Observation**，未执行 baseline、locked_test、模型候选 Planner rollout 或性能声明；已有 6.0A–C 静态 Planner 合同不等于模型 rollout。唯一下一动作：研究者审阅验收后的 checkpoint 与验证证据，不自动进入 Planner。

## 2026-09-26 STEP 6.0C Planner v1 动作域（历史时点）

研究者已冻结第一版 Planner **操作动作域**：Comp 对每个节点/时隙按当前 Raw 观测的静态 CPU 容量限制请求总和；缺容量则拒绝正分配。UAV 使用正式采集策略的六档边际控制，heading/elevation 从当前 Raw 只进入 Planner 控制侧状态；HOLD 是每架当前 UAV 的显式零速行。6.0B 的事实未改变：动态可用 CPU 仍无可靠来源，仿真器无 UAV 数值硬界。此动作域不是安全或最优声明。6.0C 仅 CPU 合同与测试，5.6B 远端未联系，训练是否完成仍未核实；无模型候选 rollout/目标函数/`locked_test`。见 6.0C 合同、实施记录和机器 receipt。唯一下一步：等待正式 best checkpoint 并由研究者另行授权模型依赖 Planner Step。

## 2026-09-26 STEP 6.0B 来源审计（历史时点）

CPU 只读源码审计得到 `STATIC_CAPACITY_ONLY`：决策时刻有带 mask 的静态 CPU 容量，未证实动态可用量；AirFogSim 原生计算回调不按节点容量裁剪，PI-JWM 正式采集器另行限制自身分配。UAV 直接执行接口没有数值硬边界；示例配置是生成/初始化设定，正式数据动作范围只是行为支持。因此 6.0A 的两项 `UNKNOWN` 均保留，Candidate 代码未改。AirFogSim 本地目录没有独立 `.git`，`git -C` 上溯到 PI-JWM；不能声称本地 AirFogSim Git SHA/clean 状态，机器凭证提供相关源码文件哈希。5.6B 远端未联系，训练结束与 best checkpoint 未核实。详见 STEP 6.0B 实施记录及机器凭证；下一步先补齐仿真器历史 Git 身份（若需要精确 commit），模型依赖 Planner 仍需另行授权。

## 2026-09-26 STEP 6.0A 状态（历史时点）

Line A：STEP 5.6B 正式训练是独立远端 run `pi_jwm_formal_train_v1_seed5601_20260924T112424Z`，源码 SHA `6e15ec2da0e3a6e0561dc821d0aaef90696a2387`；本 Step 未连接远端，仓库只保留既有 2026-09-25 过程快照，不能据此断言当前远端进度或最终 best checkpoint。Line B：STEP 6.0A 已完成 CPU 静态候选生成合同和合成 fixture 验收；Search/Learned/Hybrid 只是可插拔接口，最终方法待研究者决定。当前正式训练动作适配器仍是 `build_step5_1d_unified_model_chain_v1.py::build_action`，新编译器包装它。没有 World Model 候选 rollout、objective、proposal training、GPU、closed loop、baseline 或 `locked_test`。证据：`docs/implementation_records/STEP_06_0A_UNIFIED_CANDIDATE_GENERATION_CONTRACT_CPU.md` 和对应机器 receipt。唯一下一动作：等待正式 best checkpoint，再由研究者授权模型依赖的 Planner Rollout Step。

## STEP 5.6B 训练中快照（2026-09-25）

正式训练已按冻结配置在 RTX 4090 上运行。远端 run ID 为 `pi_jwm_formal_train_v1_seed5601_20260924T112424Z`，训练源码 Git SHA 为 `6e15ec2da0e3a6e0561dc821d0aaef90696a2387`。2026-09-25 13:34 UTC 的只读心跳为 `RUNNING`、2646/5520 completed steps；已有 step 1104、2208 两次完整 1104-window prior-only validation。中途曲线和复制日志哈希见 `docs/figures/step5_6b_live_progress_20260925/`。这是过程诊断，不是最终性能结论；`locked_test_accessed=false`、`baseline=false`、`planner=false`、`performance_claim=false`。下一动作仅为继续监控此 run。

## STEP 5.6B 预启动状态（2026-09-24，历史）

研究者已明确授权使用冻结 Formal Training Config v1 在 RTX 4090 启动一次正式训练。正式 runner 与监控/恢复路径正在做启动前验收；截至此源码快照，`formal_training=false`。5.6A 的完整 CUDA smoke 和 prior-only validation 仍是运行证据，不是性能结论。启动后的真实状态只以远端 `run_manifest.json`、`progress.json` 和 `heartbeat.json` 为准。`locked_test_accessed=false`、`baseline=false`、`planner=false`、`performance_claim=false`。唯一下一动作：完成 Go/No-Go、提交精确 source、远端 detached launch，并在 2–3 步确认后停止。

## STEP 5.6A 当前状态（2026-09-24，GPU 验收完成）

正式数据身份保持 H=2/L=4、60 条 trajectory、48/12 split、4416/1104 windows，Dataset package/hash 未改。RTX 4090 上 H=4 CUDA 前向、反向、参数更新、跨轨迹 batch、checkpoint/错误身份拒绝和完整 1104-window prior-only GPU validation 已有通过凭证；验证集 12 条轨迹均覆盖且没有重复/遗漏。未训练 smoke checkpoint 的 `L_Val=0.829751` 仅作运行诊断，不是性能结果。研究者已冻结 Formal Training Config v1，机器状态为 `FORMAL_TRAINING_CONFIG=FROZEN`、`FORMAL_TRAINING_READINESS=READY_TO_START`；`formal_training=false`、`gpu_training_verified=false`、`locked_test_accessed=false`、`baseline=false`、`planner=false`、`performance_claim=false`。唯一下一动作是另行授权 STEP 5.6B，不得自动启动。

## STEP 5.5-PATCH 历史状态（2026-09-23）

STEP 5.5 的原 CPU H=4 smoke 只消费 `runtime/` 的 1 train + 1 validation，不能作为 5520-window Trainer 证据。PATCH 新增 `FullFormalShardDataset → FullFormalTrainer`：4416/1104 全量索引、按请求加载 trajectory shard、跨 shard batch、H=4 CPU 参数更新、prior-only validation batch、checkpoint reload/错误身份拒绝已有独立凭证。原 runtime mini 与 8/4 development 路径仍保留。

旧 Dataset receipt 的 `unsupported/unresolved/fixed_support_blocked=0/0/0` 是字段计数，未检测真实 future Return birth；PATCH 对全部 5520 windows 的独立结构审计发现 8828 次按窗口与未来步计数的 Return-birth unsupported/fixed-support 事件，涉及 2901 个窗口和 60 条轨迹；143320 次已有支持的 Return continuation 未误判。新 detector 只写 target-side component 记录，不创建 current Return slot，也不删 Motion/CSI 监督。旧零值已被新审计替代。60 条 Raw 中有 213 次同一 Task 对象的 lifecycle collection 修复，涉及 50 条轨迹、124 个 trajectory-task；保留最远 lifecycle，直接 Task 状态字段不改。

机器凭证：`code/artifacts/audit/pi_jwm_step5_5_patch_20260923/`。`FULL_FORMAL_DATASET_LOADER=VERIFIED`、`H4_FULL_DATA_CONSUMPTION_PATH=VERIFIED` 指全量可索引的 CPU 数据路径和抽样执行，不表示 5520 窗口已完整正式训练。当时 `gpu=false`、`formal_training=false`、`locked_test_accessed=false`。

Formal Dataset v1 已由 60 条真实 AirFogSim trajectory 构建并机器验收：H=2/L=4、每条 96 transitions、48/12 trajectory split、4416/1104/5520 windows，五类 package、四动作 coverage、train-only normalization 与 deterministic rebuild 均通过。原 CPU H=4 trainer smoke 是 runtime 1+1 mini；PATCH 另行验证 full-shard CPU batch 路径。`formal_dataset=true` 只表示数据包 READY；在该 PATCH 时点 GPU execution 尚未开始。

以下为历史补充；该段原更新时间为 2026-09-22，当前状态以上方最新快照为准。

这是 ChatGPT 网页端进入仓库后的第一读取入口。它只提供当前快照和继续查证的路径，不替代源码、配置、checkpoint、metrics、manifest 或 audit。

## Source of truth

事实优先级固定为：当前源码/config/experiment → `AI_CONTEXT/` → 普通项目文档 → 历史聊天或推断。任何正式科研结论都必须回到第一层验证。

## 2026-09-22 历史状态

- 项目：PI-JWM（Physical-Information Joint World Model，物理—信息联合世界模型）。AirFogSim 只是参考仿真器和数据生成工具。
- 当前 active workflow：研究者最新只读 `00–06` 定义链；工程执行入口为 `docs/PIJWM_IMPLEMENTATION_TRACKER.md` 和 `docs/implementation_records/`。
- 当前状态：`STEP 5.5 = COMPLETE / FORMAL DATASET V1 ACCEPTED`，PATCH 的 full-shard CPU 数据路径另行验收。60/60 trajectory、五类 package、四动作真实 coverage、H1-H4 Motion/CSI、hash/identity、确定性重建和 runtime mini CPU H=4 smoke 均有机器证据。正式训练、GPU execution、planner、baseline、locked-test 仍未开始。
- `STEP 3.2-PATCH` 已补齐 Dataset isolation provenance、time-grid、development future-reference audit 与 normalization units；仍是 observation-only/non-locked evidence，不是正式 Dataset。
- `STEP 3.2-PATCH-RECEIPT` 已修正顶层 acceptance AND、显式 scope checks 和 frozen sample schema reuse；STEP 3.2 现正式 COMPLETE / FROZEN。
- STEP 4.4-PATCH3 已在源码中显式区分 Return requirement 的 known/unknown：冻结 current-side 不含 `Task.return_size`，所以 no slot 是 unknown，不是 no-return；unknown 或 known-required/no-slot 都不能错误 final-complete，但 side-state 可区分两者。DAG 只按有效前驱动态释放，terminal Flow completion 同步 remaining/presence/carrying/status。仍是 untrained CPU development evidence，不代表预测精度或训练结果。
- Definition 05 v1 decisions 已冻结：deterministic mean decoder；Motion/CSI family-wise mask-MSE；Phy/Comm analytic KL + warm-up/free-bits；overshooting OFF；Future Target 仅进入 family-specific training posterior；joint training；prior-only validation；checkpoint=`argmin L_Val`；逐 horizon raw-unit Motion/CSI MAE/RMSE。STEP 5.1A target、5.1B primitives/paired integration、5.1C development bundle、5.1D CPU chain 和 5.2 CPU training loop 均已有对应证据；full training 尚未开始。
- 新定义实现状态：Raw、最小 Dataset/Tensor、Typed Graph Builder、Dual-Graph Encoder、Structured RSSM World Model、5.1B loss/KL/metric primitives 已验收；5.1C additive bundle 将 12 个 paired window 的 support 对齐为 observed `10/74`，5.1D 从同一 bundle 完成 graph/encoder/world-model paired CPU integration。Physical topology、Encoder/World Model 参数仍是 development-only，模型权重未训练。
- 审计结论：时间因果、稳定 ID/index、mask/split、typed graph、`Z_t^{PI,L_g}→xi_t^Lat`、current-observation posterior、目标 RSSM 边界和逐步规则反馈已落地；完整 planner 闭环仍需后续授权与实现。
- 当前运行：没有正式 GPU 训练或远端同步任务；旧 `seed=20260832` 仍不得自动启动。
- `locked_test_accessed=false`；`formal_performance_claim_ready=false`；`formal_dataset=true`、`training_loop_implemented=true`、`cpu_optimizer_smoke=true`、`full_training=false`、`gpu=false`。

## 2026-09-22 当时最重要问题

当前实现不能按 Dataset READY、runtime mini smoke 或 PATCH full-shard CPU batch 外推性能。没有 formal training、GPU runtime、收敛泛化、校准或预测精度证据；Planner 真实反馈也未实现。

## 2026-09-22 当时建议的下一步

唯一建议是研究者另行授权 **STEP 5.6A — GPU Smoke + Formal Training Config Freeze**；在此之前不启动正式训练，也不访问 `locked_test`。

## 当前 Git

- Branch：`main`。
- Step 1 base commit：`829276241a0da72d3a5393946086daba40b0a0fe`。
- Latest commit：以 GitHub `main` 的 `HEAD` 为准；本文件不能稳定硬编码包含自身的 commit hash。读取时运行 `git rev-parse HEAD` 或查看 GitHub 分支头。

## 关键入口

- 当前方法与边界：`AI_CONTEXT/02_ARCHITECTURE.md`
- 新定义实现总表：`docs/PIJWM_IMPLEMENTATION_TRACKER.md`
- Step 1 详细记录：`docs/implementation_records/STEP_01_AUDIT.md`
- 数据和张量：`AI_CONTEXT/03_DATA_FLOW.md`
- 问题到源码：`AI_CONTEXT/04_MODULE_MAP.md`
- 当前/历史实验：`AI_CONTEXT/05_EXPERIMENTS.md`
- 已确认决策：`AI_CONTEXT/06_DECISIONS.md`
- 冲突和阻塞：`AI_CONTEXT/07_KNOWN_ISSUES.md`
- 机器注册表：`docs/registries/`
- 原始状态权威：`记录/本地计划表.md`、`记录/PIJWM主文档.md`、`记录/8.12之后推进.md`

## 最近重要变化

- 2026-09-20：STEP 4.2A-PATCH 解耦 wireless structural relation validity 与 CSI observability；missing CSI 保留 relation 并使用 mask=false/zero placeholder。return size/priority/deadline 改为 observer available but frozen Raw not exposed；stateful Flow 仍未解决。
- 2026-09-20：STEP 4.2B source audit 证明 `transmitted_size` 为 hop-local stage progress，不能推出 end-to-end Flow remaining；DAG 只提供 gating，DepData transfer 未找到。综合 verdict=`FLOW_CONTRACT_NOT_YET_SUPPORTED`。
- 2026-09-20：STEP 4.2B-PATCH 将 verdict 改为 Flow-specific evidence 的实际计算；resource gaps 与 Flow readiness 解耦，stable ID/DepData 改为 implementation fact + researcher decision boundary；provenance 增加 symbol anchors。
- 2026-09-20：STEP 4.2C-A-PATCH 通过 audit-only replay 修正 verdict：logical destination 过滤 final delivery，E2E remaining 与 holder 可因果派生，same-destination reroute 可保持 Flow epoch；`flow_completed` 禁止作为 logical completion；机器 verdict=`CAUSAL_FLOW_LEDGER_FEASIBLE`。destination change/DepData 仍需研究者决定。
- 2026-09-20：STEP 4.2C-B 实现 FlowID/Epoch/RouteRevision、Flow/Carrying 分离、Input/Return lifecycle、clean-boundary destination change、lineage 与 Raw additive state；真实 non-locked trace覆盖 Input/Return，DepData runtime=0。随后 STEP 4.2C-C 完成 Sample/Tensor additive extension；在该 Step 当时 Graph Builder 尚未开始，之后已由 STEP 4.3A 完成。
- 2026-09-20：STEP 4.2C-B-PATCH 修正 logical destination provenance：Input 使用已成立 route terminal，Return 使用 `return_destination_id`；真实 `UAV_0→RSU_0→cloudServer_4` 两跳通过单 FlowID/Epoch、固定 destination、无重复 E2E 计数验收。
- 2026-09-20：STEP 4.2C-C-PATCH 将 normalization stats 收紧为 `known=true AND presence=true AND feature_mask=true AND value!=null AND split=dev_train`，并补齐 History/target Logical/Carrying 四组全字段 semantic equality、ID/provenance tamper 检查与 target carrying future-ground-truth namespace；23/23 focused、跨时隙真实 trace、deterministic/round-trip/receipt negative checks 通过。在该 Step 当时 Graph Builder 尚未开始；之后 STEP 4.3A/4.3B/4.4 已依次完成 Builder/Encoder/World Model Contract，训练仍未开始。

- 2026-09-19：STEP 4.1-PATCH 修正最小 gap 语义：wired relation 是 Raw/simulator 有来源但未暴露，无 CSI 时用 type + mask；wired 可选 numeric state 不阻塞 03 minimum；CPU capacity 是静态 capability，并与 allocation/service/available CPU 分离。在该 Step 当时 graph builder 保持关闭，之后已由 STEP 4.3A 完成。

- 2026-09-19：完成 Step 2.4 wireless/wired/total communication Outcome 语义最终验收；wired 服务来自真实 `WiredNetworkManager.step`，空 map 与 missing 分开，冻结 Raw Trajectory Layer / 01。
- 2026-09-19：完成 Step 2.2 真实 AirFogSim 6 步轨迹与独立下一 Decision 验收；补齐 Step 2.1/2.2 机器证据 Git 追溯。
- 2026-09-09：第二个正式 seed `20260830` 完成并通过单 seed 验收；第三 seed 暂停。
- 2026-09-09：建立项目文件、依赖、artifact、实验、结果、历史方法和问答路由索引。
- 2026-09-10：新增面向 ChatGPT 网页端的 `AI_CONTEXT/`，并将三方协作和同步规则写入 `AGENTS.md`。
- 2026-09-19：STEP 3.1 冻结最小 Model-ready Sample & Tensor Contract；`H=2/L=2` 真实样本、四类 action、input/target index 隔离和 mask 语义通过机器检查。正式 batch/split builder 未开始。
- 2026-09-19：STEP 3.1R 修正 History `[t-H+1,t]`、固定 index/presence、真实 DAG 接线、typed target namespaces 和 relation endpoints；v2 Raw 与最小样本证据已重建。
- 2026-09-19：STEP 3.1F 及其最小 PATCH 已冻结；History 保留 past Action/Outcome，input index 使用 History causal union，Future Action 先做 anchor visibility 检查再引用同一 static index，future-reference 观察审计 JSON 已纳入 provenance/Git。
- 2026-09-19：STEP 3.2 完成最小 non-locked batch/split/preprocessing validation；3 trajectories、12 windows、train-only mask-aware stats、deterministic rebuild 和 round-trip 已有 artifact/test 证据，不代表正式 Dataset。

Unverified：当前没有“最终 PI-JWM 方法已冻结”或“正式性能声明已开放”的证据。

## 2026-09-22 STEP 5.1C-PATCH

- Unified bundle 对 12 个 paired windows 完成 slot-wise Physical/Communication identity proof；统一容量为 `max_entity=10`、`max_comm_relation=74`，no-prefix/pairing crop 机器检查通过。
- Flow normalization 新 stats 只从 8 个 unified `dev_train` samples 的 History 拟合；4 个 `dev_validation` samples 排除，Future Target 未参与 fit；旧 5-sample stats 仅保留为历史 provenance。
- receipt、exact upstream train lineage、runtime prior-target isolation、tensor contract、deterministic rebuild 和 serialize/reload 通过；仍为 CPU/non-locked development evidence。Route/Comp non-empty coverage 在真实 12-sample bundle 中均为 0，只验证 explicit no-op；这是未来 formal training/data coverage gate，不是完整四动作族训练证据。

## 2026-09-22 STEP 5.2-PATCH

- Stage 2/Validation 初始 latent 改为 current-observation posterior；未来递推继续 prior-only。current posterior 纳入 joint optimizer，Future Target teacher 独立且 validation 调用为 0。
- Validation 改为每个 horizon 跨完整 validation set 的 Motion/CSI numerator/count 独立归一化，再计算 `L_Val`；补 unequal-mask fixture。
- Checkpoint load 增加 schema、data identity、normalization provenance、architecture-critical config 拒绝检查；compatible reload、wrong-data/normalization rejection 均通过。receipt 为 26/26。

## 2026-09-22 STEP 5.4

- 新增 manifest-driven `FormalTrainingInterface` 与 CPU-only readiness audit；5.2 development adapter 保持回归兼容。
- readiness：`TRAINING_STACK_READINESS=PASS`、`FORMAL_DATASET_READINESS=NOT_READY`、`GPU_CODEPATH_READINESS=PREPARED`、`FORMAL_TRAINING_READINESS=BLOCKED`。
- 12 个 development samples 实际 coverage：Mobility=24、Comm=1、Route=0、Comp=0；正式 `L`、topology、Dataset/seed/训练预算仍需 researcher decision。

## 2026-09-23 STEP 5.4-PATCH2

- 四动作 adapter 与 CPU device portability 已闭合；optimizer 在最终 device migration 后创建，Route/Comp adapter support 通过 synthetic fixture。
- 当时 readiness：`TRAINING_STACK_READINESS=PASS`、`FORMAL_DATASET_READINESS=NOT_READY`、`GPU_CODEPATH_READINESS=PREPARED`、`FORMAL_TRAINING_READINESS=BLOCKED`。
- Formal Dataset 不存在，真实 development Route/Comp coverage 仍为 `0/0`；formal L/topology/budget 未决，GPU/locked_test 未执行。

## 2026-09-22 STEP 5.2

- `code/src/pi_jwm/step5_2_training_loop_v1.py` 连接当前 Encoder、Structured RSSM、5.1B target/posterior/loss/KL 原语；Stage 1 使用 family-specific posterior teacher，Stage 2/Validation 从 current-observation posterior 初始化，之后 prior-only recursive rollout。
- 配置化 curriculum 为 `1→2→4`，当前 development `L=2` 自然为 `1→2`；`beta_KL`、warm-up、free bits、optimizer、clip、seed、batch size 和 epoch/step 均进入 config。
- 真实 8/4 unified non-locked bundle CPU smoke：两步 optimizer update、4 validation samples prior-only、checkpoint save/load/resume；5.2-PATCH receipt `26/26`，`passed=true`。随后 5.3 固定 dev_train 1/2-sample preflight receipt=`GO`；这两者都不是正式性能证据。
- optimizer audit 覆盖 Encoder、RSSM dynamics、两类 prior、两类 future posterior、两类 target encoder、Motion/CSI decoder；known rule parameter count=0。Route non-empty=0、Comp non-empty=0、Comm=1、Mobility=48，Route/Comp 仍是 future formal training/data coverage gate。

## Freeze chain（2026-09-20 历史快照）

- Raw Trajectory / 01、当前最小 Dataset/Tensor / 02、STEP 4.1 mapping、STEP 4.2A existing-source input extension、STEP 4.2C-B Raw Flow、STEP 4.2C-C Flow Sample/Tensor、STEP 4.3A Typed Dual-Graph Builder 与 STEP 4.3B Dual-Graph Encoder 均已冻结。
- Causal boundary: future task schedule is internal metadata only; canonical acceleration is backward speed difference with an explicit missing-history mask.
- 当时边界：Physical topology 的 `radius_knn/radius=1000m/k=2` 仅是 development config，`research_frozen=false`；此项后来已由 STEP 5.5 正式数据协议冻结。Return multi-hop 与 same-destination reroute runtime 的历史边界保留。
- 当时状态：Definition 05 decisions FROZEN；5.1A COMPLETE/FROZEN，5.1B COMPLETE/FROZEN FOR CPU DEVELOPMENT PRIMITIVES + PAIRED INTEGRATION，5.1C COMPLETE/FROZEN FOR DEVELOPMENT，5.1D COMPLETE/FROZEN FOR CPU DEVELOPMENT INTEGRATION，5.2 COMPLETE/FROZEN FOR CPU DEVELOPMENT TRAINING-LOOP INTEGRATION。该时点的 `formal_dataset=false`、`gpu=false` 不描述当前状态。
## 2026-09-30 STEP 6.3D-3080TI-MIGRATION-QUALIFICATION 当前状态

`STEP_6_3D_3080TI_MIGRATION_QUALIFICATION=PASS`：正式 Dataset、60 条 Raw 和冻结 checkpoint 在 RTX 3080 Ti 上完成逐项身份验收；32 TRAIN / 64 Validation 锚点可加载。CPU/GPU 离散等价、CUDA formal runner 与 resume/config 身份、小规模 TRAIN HRS/S-CEM smoke 均通过。正式 FP32 batch16，短稳态中位 10.9154 unique transitions/s。正式 TRAIN tuning、Validation 比较、`locked_test` 未运行；4090 源未停机。future Return birth 固定支持限制仍在，`H4_SEARCH_COMPARISON_READINESS=SUPPORTED_WITH_MODEL_OBJECTIVE_SUPPORT_LIMITATION`。证据见 `docs/implementation_records/STEP_06_3D_3080TI_MIGRATION_QUALIFICATION.md` 和对应 `code/artifacts/protocols/pi_jwm_step6_3d_3080ti_migration_v1_20260930/`。下一步需研究者审阅。
## 2026-10-10 STEP 6.4J — r29 GPU Pilot 预检 BLOCKED

远端已精确 checkout 冻结 commit `93b3e806ee119545dd487fa6c7a8aa12a86c8390`，GPU/磁盘/无旧 runner 通过；但 deployment verifier 因 `step6_4i_episode_v1.py` source SHA 不一致而 FAIL（协议 `e3cc96...`，commit blob `8b1859...`）。远端还存在未跟踪 `step6_4j.bundle`，且运行时缺 `osmnx`、`traci`。未启动 GPU Pilot、未产生结果、locked_test=false。需研究者决定重新冻结一致身份和依赖处理，Codex 不绕过门禁。
## 2026-10-10 STEP 6.4J — r35 GPU Pilot BLOCKED

r35 跨平台部署修复和远端预检通过，正式 runner 唯一启动一次；首条真实 AirFogSim 环境构造因缺少 `sumo` 可执行文件立即停止。独立审计为 `BLOCKED/1`：0/16 搜索、0 次 CUDA 资格决策、0 次 env.step；未重试、未启动第二 episode。原始失败证据和 ZIP 已备份到 D:，locked_test=false。当前不能声称 Pilot 机制或性能通过；后续是否补齐 SUMO并重新冻结需研究者决定。
## 2026-10-10 STEP 6.4J — r36 SUMO 预检 PASS / GPU Pilot BLOCKED

远端已安装 SUMO 1.12.0，真实 AirFogSim/TraCI 环境预检通过（正式地图/config，仿真时间0.0→0.1s，清理无孤儿进程）。r36 正式 runner 唯一启动后，在首条轨迹初始化期间持续出现 `Retrieval of a route requires five parameter`，无B512搜索、无env.step；已停止 runner。独立审计为 `BLOCKED/1`，0/16搜索，资格FAIL。完整日志和失败证据已备份到 D:，locked_test=false。后续需研究者决定是否研究 SUMO版本与路由调用兼容性后另行冻结。
## 2026-10-10 STEP 6.4J r39 收口

r39 冻结提交 `0586cde90c8cc244e9f5091fd51e7c77217b817a` 已完成真实 GPU 闭环工程验收：16/16 B512 搜索、16 次真实 `env.step`、独立审计 `COMPLETED/0`。科研结论单独记录为：3744 个完整 H4 完成事件 中 0 个 scoreable，16/16 `FALLBACK_A / NO_SCOREABLE_H4`，搜索优化有效性 `NOT_ESTABLISHED`。fixed-support future Return-birth 是源码确认的候选主因，但逐候选 rejection ledger 缺失。GPU 不再保持运行，远端电源/计费待研究者手动核对；`locked_test=false`。详情见 `docs/analysis/STEP_06_4J_H4_SCOREABILITY_ROOT_CAUSE_AUDIT_20261010.md`。

- 当前r39 H4诊断（2026-10-11）：原始receipt统计已纠正归属并独立复核为3744 complete/3064 dead-end/0 scoreable H4。Live Root缺少初始因果前缀、History、candidate/RNG，且未形成root fingerprint equality receipt，故`ROOT_IDENTITY_UNVERIFIED`；没有新的reason频率或H_eff证据。GPU与locked_test仍关闭。

## 2026-10-11 Live H4原位诊断

两个真实AirFogSim live root已在目标decision callback捕获并通过内部身份验收。原Scorer旁路记录显示两个H4候选均在H1因future Return-birth fixed-support拒绝：anchor-0006为Task_5，anchor-0029为Task_15；H_eff=0，0/2 scoreable，0 scorer exception。该证据不等价r39精确重放，不外推3744事件；GPU/locked_test关闭。

## 2026-10-11 H1 Return-birth action sensitivity

18个真实live-root合法H1动作全部触发`UNSUPPORTED_FUTURE_RETURN_BIRTH`，0个H1 support pass/可评分，0个异常。Task_5与Task_15均在模型anchor已完成且缺Return Flow；Task_15 Raw lifecycle仍为computing而模型完成，约1.1e-16差异。该证据不外推r39，下一步优先状态一致性审计。

## 2026-10-11 Raw–Model–Scorer 生命周期审计

源码审计确认 AirFogSim 用 `computed_size >= task_cpu`，完成后先进入 `waiting_to_return`；Return route setter 与 Ledger 的 `create_return_flow()` 是后续显式 return action 入口。World Model route 规则不创建新的 logical Flow。两个 Live Root 的 Task_5/Task_15 以及全部 12 条 `dev_validation` Raw trajectory 已只读复核；证据目录为 `code/artifacts/audit/pi_jwm_step6_4j_raw_model_scorer_lifecycle_20261011_v1/`。Task_5 属于等待回传/固定支持边界；Task_15 是约 `1.1102230246251565e-16` 的 Raw FP64 剩余与模型零剩余边界差异。Validation 统计不是 r39 候选拒绝比例；GPU、训练、正式搜索和 locked_test 关闭。

## 2026-10-11 STEP 6.4K Deterministic Return Shadow

新增隔离 Shadow Return Flow 原型和完整 Validation Ledger replay。12 条 dev_validation 的官方 Ledger 统计为 710 waiting-to-return 无 Return Flow、713 FP32/710 FP64 potential fixed-support block、8460 known Return、5675 active、2785 completed、3 FP64/FP32 conflicts；旧 721/724 是上一帧 Route action 代理计数。规则状态机测试 8/8 PASS。冻结模型已有 Return Flow anchor 和追加一个 Shadow Flow 均完成 H1–H4 finite recursive pass，但正式 Planner/Scorer scoreability 未测试，不能宣称无需重训。证据目录：`code/artifacts/audit/pi_jwm_step6_4k_return_shadow_20261011_v4/` 与 `code/artifacts/audit/pi_jwm_step6_4k_frozen_compatibility_20261011_v4/`。GPU、训练、B512、locked_test 关闭。
2026-10-11 STEP 6.4L：真实 anchor-0006/Task_5 A/B 验证完成。A Route NOOP；B 真实 Return setter 与官方 Ledger birth PASS，但真实一步无 transfer、Task_5 failed。冻结 WM/Scorer 对该真实新 Flow 未通过：A Planner domain admission exception，B `SHADOW_ROUTE_COMM_SUPPORT_MISSING`。`ROUTE_FLOW_CAUSALITY=PASS_REAL_SETTER_AND_OFFICIAL_LEDGER`，`FROZEN_WM_H4_COMPATIBILITY=NOT_ESTABLISHED_FOR_TASK5`，`REAL_SIMULATOR_ALIGNMENT=PASS_ONE_STEP_CAUSAL_OBSERVATION`，`SCORER_SCOREABILITY=BLOCKED_BEFORE_FORMAL_SCORE`，`RETRAIN_REQUIRED=UNDETERMINED`。证据目录 `code/artifacts/audit/pi_jwm_step6_4l_route_flow_causal_20261011_v9/`；等待研究者决定 Route/Comm/Flow 合同。

## 2026-10-11 STEP 6.4L-R1 当前事实

真实 `anchor-0006 / Task_5 / frame6` 的 Route B setter 成功，但 AirFogSim 在 `_updateTask().checkTasks()` 先以旧 `last_transmission_time` 触发 `TASK_FAIL_OUT_OF_TTI`，没有新的 RB request；deadline 未到期。`UAV_0→UAV_1` 在 Raw channel 与 model relation 38 中存在，当前分类为 `TEMPORARILY_NO_SERVICE`。A 通过正式 `annotate_domain()` 后 H4 rollout 完成，原 Scorer 在 H1 因 `UNSUPPORTED_FUTURE_RETURN_BIRTH` 拒绝；B 修正整数模型索引后 Shadow Flow 完成 frozen WM H1–H4、原 Scorer `SCOREABLE/H_eff=4`，但 Shadow 分数未晋升，A/B Objective 可比性 `NOT_ESTABLISHED`。R1 证据：`code/artifacts/audit/pi_jwm_step6_4l_r1_20261011_v1/`、`..._v2/`；r39 精确等价仍 `UNPROVEN`，GPU、训练、B512、locked_test 和 STEP 6.4M 未执行。下一动作由研究者决定 Route→RB→Flow birth→TTI 的正式状态合同。
## 2026-10-11 STEP 6.4M — Route–Comm–Flow 合同状态

6.4M 已完成隔离合同和 CPU 机制验证。真实 R1 Task_5 顺序是：Route setter/Route 消费 → `waiting_to_return` 转 `returning` → 旧 `last_transmission_time` 的 TTI 检查 → `TASK_FAIL_OUT_OF_TTI` → 未进入 wireless RB service。隔离 A/B 从相同 pre-Route anchor 派生，B 的 `flow::Task_5::Return::0` 与官方 Ledger identity 一致；没有新增 AirFogSim step 或 WM transition。

当前状态：`SOURCE_EVENT_ORDER_VERIFIED=PASS`、`ROUTE_COMM_TTI_CONTRACT=RESEARCH_DECISION_REQUIRED`、`INPUT_RETURN_FLOW_STATE_CONTRACT=PASS`（单跳参考）、`DYNAMIC_STATE_INTERFACE_READINESS=PASS`（隔离 binding）、`COMMON_ANCHOR_CAUSALITY=PASS`（隔离 A/B）、`FROZEN_WM_H4_COMPATIBILITY=NOT_ESTABLISHED_FORMAL_ROUTE_SHADOW_ONLY`、`SCORER_COMPARABILITY_READINESS=BLOCKED`、`FORMAL_INTEGRATION_READINESS=RESEARCH_DECISION_REQUIRED`、`RETRAIN_REQUIRED=UNDETERMINED`。下一步只等待研究者冻结 Route→Comm→Flow→TTI 合同；GPU 和 locked_test 关闭。


## WSL 环境治理事实（2026-10-24；PIJWM-WSL-CLEANUP-001）

- 研究者使用授权（2026-10-24）：今后可以按任务需要使用 WSL，但 PI-JWM 项目文件操作只允许 `/home/shen/PIJWM` 及其真实子目录；Windows 入口 `\\wsl.localhost\Ubuntu\home\shen\PIJWM`。
- 代码、数据、项目环境、缓存、临时文件和产物均须留在该目录；不扫描/整理其他 WSL 项目或个人目录，不经符号链接越界，不直接把 `/mnt/c`、`/mnt/d` 当项目工作区。系统工具/运行库的必要加载不扩展项目文件操作范围。
- 使用前固定工作目录和进程内缓存/临时路径；目录外文件操作、系统级安装、全局配置和磁盘维护需另行授权。此条只属于本项目记忆，正式训练/GPU/大型实验/locked_test 的原有授权门不变。

- 仅为工程环境记录，不改变研究方向、算法或实验结论。完整阶段证据见 `docs/WSL_ENVIRONMENT.md` 与 `docs/WSL_CLEANUP_20261024.json`。
- 已验证 Ubuntu 24.04.3 LTS / WSL 2，WSL 2.6.3.0，只有 Ubuntu 一个注册发行版。统一轻量工作目录 `/home/shen/PIJWM` 仍仅有 README，非 Git 仓库；D 盘仍是工程主项目，不自动复制大型数据。
- 研究者先批准原生缩容，最大容量已从 1024 GiB 设为 21474836480 B（20 GiB）；之后明确批准“可以的，压实一下吧”，已完成根 ext4 fstrim 与 Windows CompactVirtualDisk 原生离线压实，返回码 0。没有注销重装、导入、设稀疏或改全局配置。
- 压实即时 VHDX 分配从 71180484608 B 降至 4728029184 B；启动验收后最终冷态 2026-10-24T08:50:20.907284+00:00 为 4761583616 B（4.434570 GiB），较本轮之前净减少 66418900992 B（61.857422 GiB）。路径 `D:/WSL/Ubuntu/ext4.vhdx`，20 GiB 上限已再次验证。不得把此前 Linux 文件删除量与本次 VHDX 回收量相加重复计收益。
- Linux 快照 2026-10-24T08:48:17.291711+00:00：ext4 可计量总量 20017922048 B，已用 3706249216 B（3.451714 GiB），普通用户可用 15221157888 B（14.175808 GiB）；目前至少 5 GiB 实验余量。元数据及预留使可写总量小于裸盘 20 GiB，未来须看实际可用值。
- D 盘最终可用 257250721792 B（239.583405 GiB）；盘级计数受其他活动影响，实际压实收益以同一 VHDX 前后分配差为准。Windows VHDX 物理占用也已低于 20 GiB，原先“仍约 66 GiB、待压实”仅为历史状态。
- 本轮完整临时恢复导出 3284480000 B、81112 成员，所有普通成员完整读取，整体 SHA-256 前后相同；启动和数据验收后已清除，不是长期备份。全部临时文件限定在 D 盘项目 tmp，没有主动在 C 盘创建项目数据。
- 压实前后 `/home/shen` 14833 条路径/模式/所有者/大小/mtime/链接目标元数据指纹相同，三个保留仓库 HEAD 与用户状态一致；README 先核验再只更新本任务段落。D 盘既有科研资产 21395 文件、37569160502 B 与元数据基线一致；原有用户工作区修改未混入提交。
- shen 登录、目录访问、标准库、系统 Python 3.12.3、Git 2.43.0、Conda base Python 3.13.11 均通过。系统可发现 pip/yaml，无 NumPy/PyTorch/pytest，尚非正式科研环境。验收后正常停止 Ubuntu，可按需启动。
- 早前四个明确授权目录已永久删除，无恢复备份保证；APT 索引缓存清理、四目录删除、20 GiB 缩容、本轮物理压实分别保留历史记录。其他个人资料、SSH、Shell 配置和保留仓库未清理。
- swap/代理等全局设置未改变，过去网络 GitHub 超时和 localhost 代理提示未专门修复。未运行训练、仿真、GPU 或 locked_test 评价，也未读取封存样本；本轮完成即停止，不自动继续维护磁盘或扩大清理。

## 文献维护入口（2026-11-01）

Zotero PIJWM实时121个唯一主条目、固定十类、收件箱0。11条分类与12条逐key批准修正已验收；3对跨项目重复仅待审不合并，另5条版本与2条贡献归属待核。文献事实及当前用途见doc/literature-notes/zotero-clean/2026-11-01/CLEANUP_REPORT.md和详细索引；不据此改变场景/模型/实验或宣称新方法完成。
