## 2026-12-15 — 历史记录保留范围精简

将 427 份旧对话、模型提示词和调用过程文件移出本仓。历史进度、任务、错误、关键分析与原始结果仍从 [历史档案](../records/history/README.md) 回查。已经失效的 2026-07-21 接续说明保留在 Git 历史。

## 2026-12-15 — 目录归位与历史编号复核

[仓库目录](REPOSITORY_LAYOUT.md)记录配置、合同、旧运行产物和档案的现址。四个 Y1 当期入口使用仓内输入快照和独立输出目录。复核 3,867 条输入的块张量和切分与整理前一致。[历史勘误](../records/history/冲突与勘误.md)另记原编号对应关系和证据边界。

## 2026-12-15 — PI-JWM 记录迁入本仓

[进度](../records/进度.md) 和 [阶段计划](../records/Plan.md) 接管当前状态入口。迁入的 Hermes 档案、组会草稿、原结果和工作树备份保留本机。迁移复算使用已保存的预测和标签，无新训练。

<!-- PIJWM R2-09A 2026-10-28 -->
## 2026-10-28 — R2-09A 确定性 CPU 服务与任务生命周期

新增版本化工程配置、`deterministic_cpu_service_lifecycle_v1.py`、15 项专项测试、验收脚本和机器回执。服务按显式 RB/速率/时间区间计算并累计 integer delivery，任务请求与每个包独立推进，固定 RSU 处理和 Mock 状态可追溯。没有修改 AirFogSim、世界模型、checkpoint、正式 pending 参数或训练协议。
<!-- END PIJWM R2-09A -->

<!-- PIJWM R2-08 2026-10-27 -->
## 2026-10-27 — R2-08 场景合同与接口

新增四份配置/Schema、scenario_contract_v1、专项测试/验收脚本和正式合同。35项通过；参数仍待研究者确认，不实现完整生命周期。

合同：docs/contracts/PIJWM_SCENARIO_CONTRACT_V1.md；报告：docs/implementation_records/STEP_R2_08_SCENARIO_CONTRACT_INTERFACES.md；最终验收：code/artifacts/audit/pi_jwm_r2_08_scenario_contract_20261027/final_acceptance_v2/result.json。无数据集访问、GPU、训练或locked_test；只完成任务3合同，不自动开始任务4。
<!-- END PIJWM R2-08 -->

<!-- V2U4REAL R2-07 2026-10-27 -->
## 2026-10-27 — R2-07 AirFogSim专项接口审计

新增动态轨迹选项、步后观测及有效RB单时隙容量适配层和8项测试，4项旧接口回归通过；两次真实AirFogSim CPU合成运行一致。原生时间/传播待决，索引失败不推送。

记录：docs/implementation_records/STEP_R2_07_AIRFOGSIM_TRAJECTORY_CLOCK_RADIO_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_airfogsim_r2_07_20261027/result.json。只用合成CPU输入，无数据集读取、GPU、训练、非train访问、下载或vendor修改；任务3/4本轮NOT_RUN，不自动启动。
<!-- END V2U4REAL R2-07 -->

<!-- V2U4REAL R2-06 2026-10-27 -->
## 2026-10-27 — R2-06 RGB/LiDAR数据审计

新增只读train模态审计、17项测试、相机逐键范围与七用途数据边界；继承旧结果、不重跑旧链。正式基线准入和知识索引推送门仍有阻塞。

实施记录：docs/implementation_records/STEP_R2_06_V2U4REAL_RGB_LIDAR_MODALITY_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_r2_06_20261027/result.json。仅train/CPU审计；GPU、训练、模型推理、validation/test/locked_test和新下载均未执行。
<!-- END V2U4REAL R2-06 -->

<!-- V2U4REAL R2-05B 2026-10-27 -->
## 2026-10-27 — STEP R2-05B 感知接口与 AirFogSim 软件接入

新增严格感知输入/输出合同、确定性 MockPerception、payload/TaskManager 适配器和 CPU 入口。固定真实帧读取、方案 B 只读追溯、7项专项测试和 `airfogsim` conda 环境两次 CPU smoke 通过；真实无线交付为 `BLOCKED_NOT_ATTEMPTED`，基础环境缺 `traci` 的阻塞也已保留。

实施记录：`docs/implementation_records/STEP_R2_05B_V2U4REAL_PERCEPTION_AIRFOGSIM_INTERFACE.md`；合同：`docs/contracts/PIJWM_V2U4REAL_PERCEPTION_INTERFACE_CONTRACT_DRAFT_V1.md`；证据：`code/artifacts/audit/v2u4real_r2_05b_20261027/airfogsim_cpu_smoke_20261027/acceptance.json`。
<!-- END V2U4REAL R2-05B -->

<!-- V2U4REAL R2-05A 2026-10-27 -->
## 2026-10-27 — STEP R2-05A 感知基线审计（草案待审）

新增R2-05A只读审计脚本/测试、五帧字段和人工评价探针、待审合同；记录适配缺口、原生GT/B差异和BEV-vs-3D冲突。

实施记录：docs/implementation_records/STEP_R2_05A_V2U4REAL_BASELINE_DATA_EVAL_AUDIT.md；草案：docs/contracts/PIJWM_PERCEPTION_BASELINE_DATA_EVAL_CONTRACT_DRAFT_V1.md；机器证据：code/artifacts/audit/v2u4real_r2_05a_20261027/result.json。未用GPU/locked_test/训练/推理服务；无正式标签写回。
<!-- END V2U4REAL R2-05A -->

<!-- V2U4REAL R2-04C 2026-10-27 -->
## 2026-10-27 — STEP R2-04C 官方标签合并规则冻结

方案B已由研究者明确选择并冻结：同ID冲突时UAV覆盖车辆，车辆独有和UAV独有对象保留。该规则是implementation-faithful policy，不声称与论文所有文字一致。五帧内存模拟通过，原始YAML未写回；不启动R2-05、GPU或locked_test。

新增V2U4Real标签合并合同、五帧内存核验脚本与73项测试；方案B由研究者明确选择，未改官方代码或正式标签。

详见 [R2-04C实施记录](implementation_records/STEP_R2_04C_V2U4REAL_LABEL_MERGE_POLICY.md) 和正式合同 `docs/contracts/PIJWM_V2U4REAL_LABEL_MERGE_POLICY_V1.md`；机器结果 `code/artifacts/audit/v2u4real_r2_04c_20261027/result.json`。
<!-- END V2U4REAL R2-04C -->

<!-- V2U4REAL R2-04B 2026-10-26 -->
## 2026-10-26 — STEP R2-04B 五帧内部几何审计完成

R2-04B 固定五帧20文件身份/读取及官方变换数学检查5/5通过；8次同ID中心距离0.129–1.113代码单位，尺寸跨端存在稳定差异，仅支持有限内部一致性。真实物理对齐NOT_ESTABLISHED；无GPU/locked_test/回放/训练/ICP。

新增审计脚本、15项专项测试与五帧证据；R2-04A及读取器相关46项回归通过。固定官方完整227项路径清单及Zotero原文重读可追溯；索引未重建，推送受阻。

详见 [R2-04B 实施记录](implementation_records/STEP_R2_04B_V2U4REAL_MULTI_FRAME_COORDINATE_CONSISTENCY.md)；实测以 `code/artifacts/audit/v2u4real_r2_04b_20261026/result.json` 为准。坐标合同已分层记录，但轴向/标定/物理时钟未独立核验；不自动开放R2-05。
<!-- END V2U4REAL R2-04B -->

<!-- V2U4REAL R2-04A 2026-10-26 -->
## 2026-10-26 — STEP R2-04A 单帧数学诊断完成，物理对齐未建立

固定 train 单帧 1752814590.2 的官方 list/list 相对变换及全点正逆/距离检查 PASS；标注仅 official_code_interpretation_only，真实物理对齐 NOT_ESTABLISHED。无 GPU、locked_test、回放或训练。

新增单帧诊断脚本、17 项新测试及机器/图像证据；29 项旧回归通过。已有索引问题仍阻止推送，未运行写入式 builder。

详见 [R2-04A 实施记录](implementation_records/STEP_R2_04A_V2U4REAL_SINGLE_FRAME_GEOMETRY.md)；原始证据 `code/artifacts/audit/v2u4real_r2_04a_20261026/result.json`。先前 R2-03 的“未执行真实变换”仅描述其历史时点；本轮新授权只完成有限诊断，没有解除 R2-04 物理验收阻塞。
<!-- END V2U4REAL R2-04A -->

<!-- V2U4REAL R2-03 2026-10-26 -->
## 2026-10-26 — V2U4Real 数据合同与证据核验（总体 BLOCKED）

新增只读审计脚本、16 键机器回执和数据合同实施记录。真实样本文件/结构读取通过；论文同步机制未提升为本地逐帧证据，时间、物理配对、坐标/标注解释和重复 PCD 成因仍阻塞。R2-04 未运行且暂不具备真实坐标验收条件；未访问 GPU/locked_test。
<!-- END V2U4REAL R2-03 -->

<!-- V2U4REAL R2-02 2026-10-26 -->
## 2026-10-26 — V2U4Real 完整真实样本准备（总体 BLOCKED）

R2-02 两个固定官方 train 包大小/SHA 通过，提取 16 个发布序列连续共同 Ouster/YAML key（64 文件），读取/结构 PASS；物理时钟/配对误差与标定方向仍 BLOCKED，合格物理配对 0。车辆 PCD 有两组不同 key 的字节重复，原因待核验。无真实变换/回放/训练，GPU/locked_test 未使用。

详见 [R2-02 实施记录](implementation_records/STEP_R2_02_V2U4REAL_COMPLETE_SAMPLES.md)；结论以实际文件和机器审计为准。
<!-- END V2U4REAL R2-02 -->

<!-- V2U4REAL R2-01 2026-10-26 -->
## 2026-10-26 — 真实训练数据与官方资料准备

R2-01 新增固定官方训练包限量准备入口、真实 PCD/来源清单与时间/坐标资料说明。取得 2 个完整 PCD 但最小三对及 YAML 仍 BLOCKED；16 项相关测试通过；未扩大到回放/无线/服务/训练。

详见 [R2-01 实施记录](implementation_records/STEP_R2_01_V2U4REAL_DATA_PREPARATION.md)；本条仅作导航，以原始文件、来源和审计为准。
<!-- END V2U4REAL R2-01 -->

<!-- V2U4REAL R1 2026-10-25 -->
## 2026-10-25 — 车—UAV 数据/仿真接口第一轮审计

新增 R1 接口审计、CPU 回放/信道探针、官方源码指纹、17 项专项测试和最小配置；真实数据/传播语义 BLOCKED，E NOT_RUN。第三方源码与历史结果未改。

详见 [STEP_V2U4REAL_AIRFOGSIM_R1.md](implementation_records/STEP_V2U4REAL_AIRFOGSIM_R1.md)。这些条目只作导航，结论以执行证据为准。
<!-- END V2U4REAL R1 -->


## 2026-10-23 — 项目记忆与文件索引建立（无代码/实验变更）

新增 `docs/PROJECT_MEMORY_AND_SOURCES.md`（研究笔记文件地图、来源优先级、阅读状态、冲突清单、上下文恢复流程）与全局 agent-dir 记忆 `C:\Users\Lenovo\.pi\agent\AGENTS.md`；在 `AGENTS.md` 加入「Project Memory and Context Recovery」一节并修正三处失效的研究笔记路径（`D:\shen\OB\科研\PIJWM` → `D:\shen\OB\科研\PKU\PIJWM`）。同时记录：当前研究方案依据 2026-10-23 组会 PPT 与 2026-10-21 组会记录，旧场景与 `00–06` 定义降为历史依据。未改动源码、配置、实验产物、Zotero 与 Obsidian，未执行 commit/push。

<!-- STEP6.4N JOINT CLOSURE -->
## 2026-10-12 — STEP 6.4N 联合入口补验完成

补齐隔离 DynamicCandidateDomainV2、Route/Comm/Comp/Mob 整体校验和真实提交、已有 returning 合法资格、Input 零服务活动clock及预测TTI终止返回/硬拒绝。32项v2测试、61项旧v1回归和Gate1–3独立重建PASS。当前最终真实证据为 `code/artifacts/audit/pi_jwm_step6_4n_20261012_v10/`，冻结模型为 `code/artifacts/audit/pi_jwm_step6_4n_20261012_wm_v5/`；较早v5/wm_v4保留为历史。单真实Root/H≤4；参数不变。正式v1仍EXPLICIT_NOOP_ONLY；预测可靠性/重训必要性NOT_ESTABLISHED、正式集成BLOCKED。未用GPU/locked_test/训练/正式搜索/6.4O。下一动作仅研究者审阅本Step。

<!-- STEP6.4N V2 CURRENT -->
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
## 2026-10-10 STEP 6.4J 收口

当前 r23 protocol/manifest 已冻结并纳入 Git 跟踪，execution_config_id=103bca16ef006869fe4da1af5f3402481c5a549ca6166bcd5e15ba9d6906fbfc。部署 verifier 对 raw/checkpoint/normalization/source SHA PASS；真实 CPU 两 episode 共 4 次 env.step，fresh-root、History 动作和真实 post-step outcome 独立审计 PASS。GPU、正式 Pilot、baseline、Hybrid、locked_test 均未运行；Git 同步后 READY_FOR_GPU_LAUNCH=true。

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

## 2026-10-04 STEP 6.4F（已完成当前授权范围）

STEP_6_4F=PASS；Comm当前资格修复与真实一步机制通过。共同谓词：Task present、offloading/transmitting、未完成，再与唯一合法活跃无线Flow绑定相交。Flow对象不删除，Flow存在不等于可执行。TRAIN4416/Validation1104完整静态前后审计与输入SHA一致；32/64搜索anchors中28/57的根候选域改变。真实TRAIN anchor0041：Task_24（offloading），UAV_1→vehicle_7，RB0/start0/width1，setter与真实无线传输事件一致，4.5→4.6s一次决策步；候选A独立episode、模拟NO_SCOREABLE_H4、同一bridge、无Comm的canonical合法动作亦4.5→4.6s。Future Target poison不改变当前输入/动作。FORMAL_SEARCH_EVIDENCE_REUSE=TARGETED_REQUALIFICATION_REQUIRED：7个Validation起点有覆盖全部H1–H4分支的规则不变量证明，另外57个旧raw无完整候选/预测轨迹，不足以证明winner/ranking不变。最小建议重新验证57×5×3方法B1024=855及57×5 MH B512=285，共1140cases；仅建议，未授权、未执行。旧TRAIN调参28/32根域受影响，不声称历史调参验证新域；K4/rho0.1按本轮研究者指令保持，不自动retune。B512_EVIDENCE_REQUALIFICATION_REQUIRED=true；PLANNER_V1_CLOSED_LOOP_B_WM=512作为研究者working-budget保留。CLOSED_LOOP_PRE_FORMAL_READINESS=READY_FOR_FALLBACK_DECISION仅表示执行机制就绪，不解除搜索证据重新验证门。FINAL_FALLBACK_POLICY=RESEARCHER_DECISION_PENDING；SEARCH_METHOD=MH-CEM pure-search骨架，非最终hybrid。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED；Stage B=NOT_STARTED / DEFERRED；GPU=NOT_USED；locked_test=false。唯一下一动作是研究者审阅旧证据重新验证范围及fallback决定，不自动开跑。

证据：`docs/implementation_records/STEP_06_4F_COMM_ELIGIBILITY_RECONCILIATION.md`；`code/artifacts/protocols/pi_jwm_step6_4f_comm_eligibility_v1_20261004/09_final_acceptance_receipt.json`；`code/artifacts/protocols/pi_jwm_step6_4f_comm_eligibility_v1_20261004/07_formal_search_evidence_reuse_assessment.json`。历史6.4E BLOCKED及旧搜索accepted状态仅在旧定义内保留。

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

## 2026-10-01 STEP 6.3D FORMAL VALIDATION STAGE A（当前运行）

研究者已单独授权并启动 Formal Validation Stage A（仅 B1024）：64锚点×5 seeds×3方法=960 cases，名义预算983,040。2026-10-01北京时间19:26在RTX3080Ti/CUDA/FP32/batch16启动，启动前源码/768 TRAIN/771文件SHA/64锚点/checkpoint/执行身份全部PASS，Validation起点0。首批2个case已通过身份检查并持久备份；这是运行快照，不是最终效果结论。STEP_6_3D_VALIDATION_STAGE_A=RUNNING，VALIDATION_COMPARISON=RUNNING，SEARCH_METHOD=NOT_SELECTED，Stage B=NOT_STARTED，locked_test=false；future Return-birth限制保留。唯一下一动作是监控并备份Stage A，960完成后独立验收并停止。选择范围仅Planner v1 structured-search backbone/pure-search baseline，不是最终hybrid planner冻结。

记录：`docs/implementation_records/STEP_06_3D_FORMAL_VALIDATION_STAGE_A.md`；启动前机器收据：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/01_launch_preflight_receipt.json`；动态监控与本地备份在该运行目录。下方均为较早阶段快照，关于未授权/Validation0的表述不能代表当前运行。

# 项目结构与知识入口变更记录

> 2026-10-01 当前：PRE_VALIDATION_BLOCKER_CLOSURE=PASS，PRE_VALIDATION_AUDIT=PASS，VALIDATION_GO。研究者已明确CEM更新门统计当前轮实际完成的不同可评分四步候选；历史重采样可计入，retained-only不计入，原solver无改动。runner已分primary/diagnostic，1024完成后硬停止，256/512另行授权；六类配对统计及Return/scorer诊断完整。旧TRAIN 768 raw/log/05/06及原执行身份保持，TRAIN_REUSE_VALID=true、TRAIN_RERUN_REQUIRED=false，两种CEM仍(4,0.1)。新3080Ti Validation身份单独冻结。VALIDATION_RESULT_COUNT=0，VALIDATION_COMPARISON=NOT_STARTED，SEARCH_METHOD=NOT_SELECTED，locked_test=false；future Return-birth限制保留。唯一下一动作是研究者审阅并单独授权Stage A；本次不启动GPU或Validation。 入口：`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_BLOCKER_CLOSURE.md` / `code/artifacts/protocols/pi_jwm_step6_3d_pre_validation_blocker_closure_v1_20261001/08_final_pre_validation_acceptance.json`。

> 2026-10-01 当前：STEP 6.3D Validation 前审计完成：PRE_VALIDATION_AUDIT=BLOCKED、VALIDATION_NO_GO。数学、预算/缓存、batch16四步可完成性、随机/顺序独立性及统计 oracle 通过；CEM 旧候选重放触发更新的“newly”定义待研究者确认，runner 缺六类配对/Return/scorer 汇总与 Stage A 停止门。TRAIN MH-vs-S=26胜/58平/12负，仅诊断。TRAIN closure PASS 和两种 (4,0.1) 配置保留；Validation=0、SEARCH_METHOD=NOT_SELECTED、locked_test=false，future Return birth 限制不变。唯一下一动作是明确语义并授权必要修补后再审计；本次不启动 GPU/Validation。 入口：`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_SCIENTIFIC_IMPLEMENTATION_AUDIT.md` / `code/artifacts/protocols/pi_jwm_step6_3d_pre_validation_audit_v1_20261001/09_pre_validation_audit_receipt.json`。

## 2026-10-01：STEP 6.3D FORMAL TRAIN TUNING CLOSURE

新增只读远端 TRAIN 结果备份及本机独立验收脚本；768 raw JSON、日志和两份 runner 收据经逐文件 SHA 核对、重建四组 CEM 排名，生成逐组/逐锚点诊断、接受收据、ZIP/tar 与 SHA manifest。同步实施记录、AI_CONTEXT、权威计划/进展和实验/结果索引；Validation 未启动，方法未选，模型与搜索规则未改。

## 2026-09-30：STEP 6.3D-PREFLIGHT-PATCH

按冻结静态分层/哈希规则替换 8 个零 Objective cohort 锚点，保留历史清单和 Raw；精确重放 8 个新 deadline sidecar。新增共享批量一步转移、现有 `B_WM` cache 接口、真实 TRAIN 一步/H4 等价与 CPU 吞吐，以及 32-anchor H4 支持诊断和 SHA 验收。Patch PASS，H4 readiness 待研究者判断；正式方法比较未运行，搜索方法未选。

## 2026-09-29：STEP 6.3D CPU 搜索路径进行中

新增 Formal TRAIN/Validation 确定性锚点清单、只读因果 deadline sidecar、共享 HRS/S-CEM/MH-CEM 结构化 proposal 与 H4 固定预算搜索路径。定向合同测试及 synthetic exact oracle 通过。完整 TRAIN tuning 和 Validation comparison 尚未结束，搜索方法未选；未用 GPU、`locked_test`、训练或闭环。

## 2026-09-29：STEP 6.3B/6.3C-PATCH 收口

研究者冻结 Comm 当前可绑定 Task 子集选择与 TRAIN 条件 selected-task-count 支持；Route-created Flow 历史行从 Planner-v1 投影目标排除并保留 raw provenance。新增 4416 TRAIN H1 projected self-replay、Comp residual 诊断和接受收据；更新 CandidateDomain 前后统计、AI_CONTEXT、authority/process records、registry 和索引。Comp 精确值差异及未见结构残余保留；未进入 6.3D。

## 2026-09-29 STEP 6.3B

Frozen the Formal TRAIN-backed Planner v1 Comm/Comp/shared-Mob structured candidate grammar and joint-support admission policy. Added TRAIN-only catalog, multidimensional support labels, state-conditioned validator, and focused tests; corrected the 6.0A repeated-Task Comm row rejection. Route no-op, Objective, model and checkpoint are unchanged. This is no optimizer or performance claim.

## 2026-09-28：STEP 6.3A Candidate support 审计

新增 Formal TRAIN action-support 审计脚本、13 份机器收据与实施记录；确认 Comp 可由 frozen causal CPU inner rule 和 global alpha `{0.5,0.75,1.0}` 重建，独立 Comm/Comp/Mob 因子化不受联合数据支持。更新当前 AI_CONTEXT、计划、进展与知识索引入口；未实现候选 optimizer 或运行模型 rollout。

## 2026-09-28：STEP 6.2B-PATCH Route no-op 收口

研究者冻结 Planner v1 每 horizon Route 为空；6.0C 准入层拒绝所有非空 Route，4.4/learned Route/checkpoint 不变。新增拒绝与缺席编译测试、8 份 CPU 机器收据、Patch 实施记录并同步 AI_CONTEXT/权威计划。`STEP_6_2B=PASS` 限于 Objective scorer/比较器合同；原 6.2B blocked 收据保留历史。

## 2026-09-28：STEP 6.2B scorer 实现与语义阻塞

新增 supplied-rollout 五项 Objective scorer、严格字典序、focused tests、非锁定 validation 冻结 checkpoint CPU 集成和 13 份 additive receipts；修正 Planner side-state Comm RB denominator。bounded Route audit 发现 pending Flow 准入和同路径 Host 更新合同冲突，故仅提交可复核的 `BLOCKED_ON_OBJECTIVE_SEMANTICS` 证据，不展开候选方法或闭环。

## 2026-09-28：STEP 6.1 冻结训练模型候选推演预检

新增正式 checkpoint 上的 CPU 候选推演模块、每步因果动作编译 helper、validation/Raw 机制验收脚本、focused tests、七份机器收据与实施记录。同步 Tracker、计划/进展/发现、权威进展和 AI_CONTEXT；6.0A–C 合同、模型结构、正式数据/配置、checkpoint 与 AirFogSim 源码保持不变。此项是机制证据，不是候选选择或性能结果。

## 2026-09-28：STEP 5.6C 正式训练最终验收

- 新增本地 CPU 验收脚本与负例测试；5520 步、五次完整验证、最终 strict `argmin L_Val`、best/latest 相同模型张量及 bounded H4 inference 均通过。tracked SHA manifest 冻结 local-only best checkpoint 身份；没有 baseline、locked_test、Planner rollout 或性能声明。

## 2026-09-26：STEP 6.0C Planner v1 操作动作域

新增静态 CPU 预算、UAV 六档核心域/显式 HOLD/H4 控制侧验证、跨后端池准入、机器合同与 CPU 合成测试；正式训练与 AirFogSim 源码不变。

## 2026-09-26：STEP 6.0B 可行性来源审计

- 增加 CPU/UAV 本地源码、配置、正式行为数据与 World Model 对照的五份机器凭证及实施记录；没有找到动态可用 CPU 或 UAV simulator hard numeric bound，Candidate 两项 UNKNOWN 保留。记录 AirFogSim 缺独立 Git 元数据，禁止误用 PI-JWM SHA 作为其身份。未改正式训练、World Model 或第三方源码。

## 2026-09-26：STEP 6.0A CPU Candidate Contract

- 新增四动作高层候选、三态约束、当前固定支持、正式动作 adapter wrapper、三类 backend 接口、暖启动与去重池；合成四动作 fixture 的全部正式张量逐值等价。5.6B 训练源码/配置/数据和远端进程未触碰；没有候选模型 rollout、GPU、`locked_test` 或性能声明。

## 2026-09-25：STEP 5.6B 中途过程可视化

- 从正在运行的正式训练复制只读日志快照，新增可重复绘图脚本和带 SHA 凭证的训练/验证图。图截至 2646/5520 步和两次完整验证；训练进程及源代码未改，尚无最终性能结论。

## 2026-09-24：STEP 5.6B Formal GPU Training Launch 预启动

- 新增正式 runner，复用冻结训练栈；提供逐步 metrics、全量 prior-only validation、atomic heartbeat、checkpoint/resume 身份约束。提交前不启动训练，运行状态由远端机器文件提供。

## 2026-09-24：STEP 5.6A-CONFIG-FREEZE

- 落地研究者批准的 Formal Training Config v1；development defaults 和历史 checkpoint 兼容路径保持不变。
- 修正 validation availability bookkeeping，并以真实 target masks 生成 CPU correction receipt；原 GPU validation receipt、official metrics 和 `L_Val` 未修改。

## 2026-09-24：STEP 5.6A GPU Smoke 与完整 Validation 验收

- RTX 4090 上正式数据 H4 batch 1/2/4/8 的 CUDA 前向、反向与少量 optimizer step 通过；加入 4416 train-window 确定性 trajectory sampler、portable current-state 构造与 fixed-support 映射修复。
- 完整 1104-window prior-only GPU validation 经四组互斥轨迹合并通过；这是未训练 smoke 模型的运行证据，不是性能结果。正式训练数值配置仍待研究者决定，未进行 formal training、locked_test、baseline 或 Planner。

## 2026-09-23：STEP 5.5-SHARE Formal Dataset v1 Export Bundle

- 基于已接受的 Formal Dataset v1 生成本地 portable Training Bundle 与 Raw Add-on Bundle；仅提交分享 README、manifest、内容清单和 verification receipt，Dataset 内容与 identity 未变化。


## 2026-09-23：STEP 5.5-PATCH Full Consumption & Fixed Support

- 新增 Formal Dataset 全量索引、trajectory shard 按需 batch 加载与 `FullFormalTrainer`，CPU H4/验证/checkpoint 机器验收独立于旧 runtime 1+1 mini smoke。
- Future Return birth 使用真实 typed target Flow 与 current Flow support 检测，组件级计数 8828/0/8828；原字段零计数不再作为结构结论。
- 审计 Raw 213 次 lifecycle collection repair；同一 Task 对象、保留最远 lifecycle、无直接 Task 结果字段修改。
- 知识索引的 tracked-file inventory 改为只读取 Git 已跟踪文件，避免把原有未跟踪 `TASK/` 和绘图脚本的路径/哈希写进 GitHub 索引。

## 2026-09-23：STEP 5.5 Formal Dataset v1 Build & Acceptance

- 新增真实 AirFogSim 60-trajectory causal collector、H2/L4 sharded Formal Dataset builder、coverage/determinism/finalization/CPU interface acceptance 工具与 focused tests。
- 五类 package 使用 portable relative paths 和 mandatory SHA-256；tracked manifest 保存 protocol、seed/split lineage、coverage、normalization、package identity/size、acceptance/rebuild/smoke receipts 与 regeneration command。
- Machine verdict：Training Stack PASS、Formal Dataset READY、GPU Codepath PREPARED、Formal Training BLOCKED；GPU/formal training/locked test 均未执行。

## 2026-09-22：STEP 5.2 Training Loop / Curriculum / Joint Training

- 新增配置化 CPU development training loop：Stage 1 posterior-assisted warm-up、Stage 2 prior-dominant recursive curriculum、KL warm-up/free bits、joint optimizer audit、prior-only validation、`L_Val` selector 与 checkpoint/resume。
- 8/4 unified non-locked development smoke 完成两步 optimizer update；focused 9/9、current regressions、compileall、receipt tamper checks 通过。Receipt 与 compact audit 位于 `code/artifacts/protocols/pi_jwm_step5_2_training_loop_v1_20260922/`，checkpoint `.pt` 保持 local-only。
- 保持边界：`full_training=false`、`gpu=false`、`formal_dataset=false`、`locked_test=false`、`performance_claim=false`；Route/Comp non-empty coverage=0，未执行 STEP 5.3。

## 2026-09-22：STEP 5.1D-PATCH Evidence / Context / Action-Coverage Closure

- 将 5.1D 的 compact acceptance receipt、manifest、pairing/identity/action audit、gradient/recursive/metric summary 和 normalization lineage audit 纳入 GitHub 可追踪 evidence；巨大 full audit 与 binary package 保持 local-only。
- receipt 拆分 `executed_scope` 与 `forbidden_scope`，required checks 取实际 AND；47/47 checks 通过，tamper required check 与 forbidden scope 均会失败。
- 机器核对 unified stats 的 8 个 `dev_train` source IDs、4.2A frozen `batch.json` 恢复的 upstream fit source，以及逐窗口 `normalized_samples.json` lineage；真实 coverage 为 Mobility=48、Comm=1、Route=0、Comp=0，Route/Comp 仅显式 no-op。
- 增加真实 paired runtime prior-target isolation 与 posterior target sensitivity；保持 CPU/non-locked、无 full training/GPU/formal Dataset/locked_test/Planner/performance claim；随后由 STEP 5.2 接入 CPU development loop。

## 2026-09-21：STEP 5.0 Definition 05 Decision Freeze / Context Sync

- 新增 Definition 05 loss/training/evaluation 决策合同与 STEP 5.0 实施审计记录，冻结 10 项研究者决策；与旧只读 Definition 05 冲突的 NLL/Event/Residual/overshooting 条款由更晚的明确决策取代。
- 审计当前 STEP 4.4、Dataset/Tensor 与历史 loss/metrics/RSSM/training runner，逐项标注 `DIRECT_REUSE`、`MINOR_MODIFICATION`、`STRUCTURAL_CHANGE`、`MISSING` 或 `HISTORICAL_ONLY`。
- 当前训练前阻塞为未来逐 RB CSI target 缺失，以及未来 Motion position 尚未归一化并张量化。未实现 STEP 5.1，未训练、未用 GPU、未访问 `locked_test`、未生成正式 Dataset。

## 2026-09-21：STEP 4.4 Structured RSSM World Model Contract

- PATCH3：冻结 current-side 缺少 `Task.return_size`，所以 real adapter 显式保留 Return requirement unknown，unknown/known-required-no-slot 均阻止虚假 final completion且 side-state 可区分。DAG release 只看有效前驱并要求全部完成；terminal Flow 使用冻结 status vocabulary 同步 COMPLETED，partial/intermediate 保持非完成。focused 30/30、正式 receipt 92/92、6 文件独立重建 hash/size equality 通过；STEP 4.4 COMPLETE / FROZEN。

- 研究者将 wireless outage 冻结为独立 known stochastic service event，并关闭 learned outage/rate/service residual heads。
- 新增 structured h/z、diagonal-Gaussian prior/posterior、四类局部 Action routing、独立 dynamics graph interaction、vehicle/CSI learned heads、deterministic rules、dynamic graph rebuild 与 recursive prior rollout。
- wired capacity 从真实 source config 读取；Flow Carrying-derived membership/count 与真实 `WiredNetworkManager` equality 通过。focused 16/16、machine receipt 71/71。
- artifact 明确为 untrained CPU development evidence；无 Loss/optimizer/Training/GPU/Planner/locked-test/formal Dataset/performance claim。
- PATCH2：existing Return Flow 只按 current-support `(task_index, flow_type_index=Return)` 绑定，Input/其他 Task Return 不可替代；`future_return_birth_supported=false`，缺少 required slot 时阻止 final completion并输出 side-state。focused 26/26、machine receipt 91/91。

## 2026-09-20：STEP 4.3B-PATCH Cross-Processor Formula & Z_PI Structural Interface Closure

- P2A/P2C value processors now consume the complete Definition 03 joint contexts, with gates and values kept as separate processors.
- `Z_t^{PI,L_g}` output preserves all eleven STEP 4.3A structural blocks; semantic equality, complete digest and serialize/load checks include structural side information.
- Comm CSI width is derived from tensor-contract `n_comm_rb` with explicit mismatch rejection. Acceptance artifact reports 48 required and 29 negative/counterfactual checks, all passing; evidence remains untrained CPU development only.

## 2026-09-20：STEP 4.3B Definition 03 Dual-Graph Encoder Contract

- 新增 mask-explicit type-specific MLP、Physical/Agent/Task/Flow object-wise GRU、五类 directed relation processors、family-wise masked mean、独立 node update 与 P2A/P2C。
- Logical Flow 与 Carrying 独立编码后 fuse，只形成一个 Flow relation latent；Future Target/Action、delivered、Epoch 和 numeric ID 不进入 learned inputs。
- 新增 additive Physical-relation train-only stats、input audit、37 项 actual-AND receipt、counterfactual/permutation/round-trip/CPU backward 证据。
- artifact 明确为 `UNTRAINED_DEVELOPMENT_ENCODER_EVIDENCE`；无 World Model、prediction、loss、planner、training、GPU 或 locked_test。

## 2026-09-20：STEP 4.3A Definition 03 Typed Dual-Graph Builder Contract

- 新增冻结 Tensor `history[-1]` 到 11 个 typed Physical/Information/cross-domain blocks 的确定性 builder；Flow 保持 logical multiedge，Carrying 仅为 side state。
- Physical topology 只读位置/运动与显式 development config；Comm validity 与 CSI mask 分离，Align/GeoComm 不引入旧 Task/Flow↔Physical shortcuts。
- acceptance 对 24 项 required checks 实际 AND，并保存 20 项 negative/counterfactual、deterministic digest、round-trip 与 source hashes；未实现 Encoder、GNN、World Model、Loss、Planner 或训练。

## 2026-09-20：STEP 4.2C-C-PATCH Presence-aware Normalization & Full Flow Semantic Coverage

- Flow normalization stats 固定为 `known=true AND presence=true AND feature_mask=true AND value!=null AND split=dev_train`，并补 presence=false completed/superseded repeated-lineage negative fixture。
- Sample/Tensor receipt 新增 History/target Logical/Carrying 四组全字段 semantic equality、ID/provenance tamper、target carrying future-ground-truth namespace、target namespace/Epoch、placeholder/bounds/route-mask 与 normalization policy 的实际 required checks。
- 更新 contract/record/Tracker/AI_CONTEXT、重建 artifact/manifest；23/23 focused、deterministic rebuild、serialize/load 和 scope 通过；未触及 Graph Builder、模型、训练、GPU 或 `locked_test`。

## 2026-09-20：STEP 4.2B Stateful Flow Source Audit

- 新增 Definition 03 Flow source audit helper、builder、focused tests 和 provenance artifact。
- 机器化记录 Input/Return/DepData、Task/Flow progress、Flow/Hop、route revision 和 remaining source gap；综合 verdict 为 `FLOW_CONTRACT_NOT_YET_SUPPORTED`。
- 同步 Tracker、authority records、AI_CONTEXT；未实现 Graph Builder、模型或训练。

## 2026-09-20：STEP 4.2B-PATCH Flow Readiness Receipt

- Flow verdict 改为由 Flow-specific evidence 实际计算，并加入 verdict tamper negative test。
- dynamic CPU/storage/wired queue 等与 Flow readiness 解耦；stable Flow ID 与 DepData 改为 implementation fact + researcher decision boundary。
- provenance manifest 增加 source symbol、semantic claim 和 symbol-level anchor。

## 2026-09-20：STEP 4.2A-PATCH Comm Mask Semantics & Gap Reclassification

- 解耦 wireless structural relation presence/validity 与 CSI observed/mask；missing CSI 保留 relation，Sample/Tensor 使用 masked zero placeholder 和 missing reason。
- 强化 Sample/Tensor validator 与 machine counterfactual，覆盖无线/有线 no-CSI、absent relation、tampered validity 和 masked placeholder。
- return size/priority/deadline 改为 simulator observer available but frozen Raw not exposed；stateful Flow 继续 Raw-insufficient，未实现 Graph Builder。

## 2026-09-20：STEP 4.2A Existing-Source Graph Input Additive Extension

- 新增独立 Raw amendment / Sample v5 / preprocessing v1 / Tensor v3 链路，把 position、wireless CSI、wired typed relation、CPU static capability、Task demand/progress/elapsed 与 Src/Host/Exec/Ret 输入化。
- 保持 History union、Future Action、trajectory split、train-only normalization 和 mask/index 合同；旧 Step 2/3 artifacts 不覆盖。
- 新增 focused tests、validation receipt、gap-resolution overlay 与 hash/provenance manifest；stable stateful Flow 继续 blocked，未实现 graph builder、模型或训练。

## 2026-09-19：STEP 4.1-PATCH Minimum Gap Semantic Correction

- wired 最小 relation 改为 simulator/Raw topology 已有但尚未逐 Decision 暴露；以 relation type + CSI mask 表示，无需伪造 CSI。
- wired 可选动态 numeric state 标记为非 03 minimum；CPU capacity 改为 Agent static capability，并与 Comp allocation、actual service、dynamic available CPU 分离。
- 更新 validator negative tamper、mapping artifact、原 Step 4.1 记录、Tracker、authority records 与 AI_CONTEXT；仍未实现 graph builder 或训练。

## 2026-09-19：STEP 4.1 PI Graph Object–Field–Relation Mapping

- 新增机器 mapping schema、四张独立 matrix、validator/focused tests 和 hash/provenance artifact。
- 冻结严格 Physical/Information 字段归属、Task-Agent 四类关系、Flow/DAG 边界与 forbidden placement；未实现图构建或模型。
- 同步 Tracker、authority records、AI_CONTEXT 和项目索引；scope 保持 training/GPU/locked_test/formal_dataset 全 false。

## 2026-09-19：STEP 3.3F Tensor Semantic Completeness

- Model-ready sample 升级 v4，因果 Static/History/Target 保留真实 entity type；Raw schema 与时间边界不变。
- Tensor 升级 v2：增加 Past Outcome H-1 轴、完整 Target entity/task/flow/service、固定 category vocab 和 Comp `allocated_cpu_per_s`。
- machine receipt 对 required semantic checks 取 AND；STEP 3.3 与定义 02 按当前最小数据合同冻结。

## 2026-09-19：STEP 3.3 Model Input Tensor / Collation Contract

- 新增 CPU NumPy fixed-shape JSON sample collation、builder、focused tests 和 machine-readable schema/manifest artifact。
- 保持 STEP 3.1F History-union index、anchor visibility、presence/mask 与 target-only namespace；容量超限拒绝并提供 NPZ round-trip。
- 未进入双图、World Model、Loss、Planner、训练、GPU 或 `locked_test`。

## 2026-09-19：Step 2.4 通信 Outcome 语义最终冻结

- 真实 wired service 接入 `WiredNetworkManager.step` 返回值，Raw Contract 拆分 wireless/wired/total delivered data。
- 固定 `{}` observed no-service 与 `null + mask=false + missing_reason` unavailable 的区别；真实 6 slot / 7 Decision / 14 checks 证据已生成。
- Raw Trajectory Layer / 定义 01 COMPLETE / FROZEN；Dataset/Tensor、模型和训练未开始。

## 2026-09-19：Step 2.1 真实 AirFogSim 验收

- 完成 Step 2.3 Raw Contract 因果完整性收尾：future-task 隔离、真实 CSI/CPU/slot outcome、return route 与双 acceleration 字段全部验收，Raw Trajectory Layer / 01 冻结。
- 完成 Step 2.2 真实 6 步 Raw Trajectory 和独立下一 Decision 验收；Route/Comm/Comp 覆盖真实动作与显式 no-op。
- 版本控制 Step 2.1 v3 和 Step 2.2 的 JSON/manifest，补齐 GitHub 机器证据。
- 新增真实单轨迹四类动作接线与 Outcome/next Decision 证据，修正 vehicle degree/UAV rad heading 合同，纠正 Step 2 专项测试数量为 6。

## 2026-09-18：新定义 Step 1 实施审计

- 将研究者只读 `00–06` 设为当前目标定义链，旧 P4/P6/P0–P10 工作流和结果逻辑归档，原文件与证据不移动、不删除。
- 新增 `docs/PIJWM_IMPLEMENTATION_TRACKER.md`、`docs/implementation_records/README.md`、Step 1 主报告和数据/双图附件。
- 审计确认时间因果、稳定索引、mask/split 等可复用，同时记录严格双图、四类动作、RSSM 边界、逐步规则反馈和完整 planner 闭环的结构性缺口。
- 同步权威计划、AI_CONTEXT、项目/架构/科研/实验/结果索引与机器文档路由；模型、数据、loss、planner、checkpoint 和实验产物未修改。
- 验证使用既有 synthetic CPU 合同 49 项；它们不构成新定义验收。未启动 GPU、未访问 `locked_test`、未进入 Step 2。

## 2026-09-08：第一阶段索引建立

- 新增 `PROJECT_INDEX.md`、`ARCHITECTURE.md`、`RESEARCH_STATUS.md`、`EXPERIMENT_INDEX.md`、`RESULTS_INDEX.md`。
- 新增 `PROJECT_RESTRUCTURE_PLAN.md`，明确训练同步期间的保护边界、分阶段迁移和回滚要求。
- 只读盘点了当前代码、记录、文献、会议材料和机器证据；未移动、删除、重命名或覆盖任何训练/同步产物。
- 首个单 seed 正式验收、当前运行中的 seed、P6 和 `locked_test` 边界均按机器产物和最新过程记录登记。
- 发现并记录当前 PPT 文件与旧 PPT 验收 JSON 的页数和 SHA-256 不一致；未擅自重新验收或改写 PPT。

后续每次索引更新应说明：变更原因、受影响入口、是否触及研究定义、是否触及训练/同步保护区、验证结果和回滚位置。

## 2026-09-09：第二个正式 seed 验收登记

- 登记 seed `20260830` 正式 run 和独立验收入口，并把状态从“运行中”更新为“单 seed通过后暂停”。
- 未改变研究定义、模型、数据、训练配置或阈值；正式产物和验收报告均为新增证据。
- 验证结果为 manifest `79/79`、strict reload `0/0`、9项数值门全部通过；`locked_test`未访问。
- 当前仍需 seed `20260832` 和三 seed审计才能关闭 P4；没有开放 P6。

## 2026-09-09：项目知识与工程结构重构第二阶段

- 新增用户学习路径、AI 检索指南、代码状态索引、已知冲突和归档候选门。
- 在 `code/src/pi_jwm/`、`code/scripts/` 和 `code/tests/` 增加目录级导航，明确当前正式、支撑、原型和历史兼容边界。
- 新增文件、Python 依赖、artifact、实验、结果、文档权威和延后任务注册表，以及可重复生成/`--check` 的索引脚本。
- 自动映射覆盖 828 个项目文件、604 个 Python 节点和 802 个 artifact 一级目录；12 个 BOM 解析误报修复后 Python 解析错误为 0，14 个历史 manifest 权限错误被如实保留。
- 识别 211 个历史 Python 候选；94 个仍有反向引用、93 个仍有直接测试、0 个被当前正式节点引用。基于全量测试基线和 provenance 风险，本轮采用逻辑归档，没有移动、删除或覆盖任何历史代码与 artifact。
- seed `20260832` 和远端同步已登记为延后且需用户授权；没有启动 GPU、同步或访问 `locked_test`。

## 2026-09-09：长期协作与快速问答闭环

- 将用户科研决策权、AI 独立质疑义务、通俗解释顺序和证据边界写入永久治理与协作指南。
- 将重要实验注册表升级为统一字段合同；新增 6 类历史方法语义注册和 5 类常见问题路由。
- 正式结果注册表现会自动对照原始 acceptance JSON 的 SHA-256、seed、epoch、状态、9 项指标和 `locked_test` 边界；当前 2 项正式结果全部一致。
- 新增只读查询工具，可按自然语言、精确旧实验目录名或精确代码文件名定位入口；查询始终提示回到原始证据验证。
- 最终映射覆盖 834 个项目文件、606 个 Python 节点和 802 个 artifact 一级目录；Python 解析错误 0，历史 artifact 控制文件读取错误 14 个原样保留。
- 验收：统一 `--check`、项目知识/结构 27 项、正式 P4 210 项、compileall 和 diff 检查通过；全量 1636 项为 0 failure/21 个已登记环境或历史错误。
- 本轮未修改研究方法、训练合同或原始产物，未启动 GPU、seed `20260832`、远端同步或 `locked_test`。

## 2026-09-10：ChatGPT AI_CONTEXT 与三方协作闭环

- 新增 `AI_CONTEXT/00_PROJECT_STATE.md` 至 `08_CHANGELOG.md`，分别覆盖当前状态、研究背景、真实架构、数据流、模块地图、实验、研究者决策、已知问题和重要变化。
- `AGENTS.md` 按用户明确授权增加 Research Engineer、ChatGPT Web、研究者三方边界，以及 Context Consistency Check、Git commit/push、私人笔记禁区和冲突处理规则。
- 文档权威注册表新增 ChatGPT 首入口；问题路由新增 `ROUTE-CHATGPT-ONBOARDING`；知识索引生成器会验证九个上下文文件及关键证据边界。
- 当前生成快照覆盖 844 个项目文件、607 个 Python 节点和 802 个 artifact 目录；九个 AI_CONTEXT 文件和 6 类问题路由有效，当前 artifact 控制入口读取错误为 0。
- 验证：AI_CONTEXT 6/6、项目知识/结构 28/28、正式 P4 210/210、compileall 和 diff 检查通过；全量 1643 项为 0 assertion failure/17 个已登记环境或历史错误。
- 未修改模型、loss、metrics、tensor、协议、checkpoint、实验结果或 `code/artifacts/`。

- 2026-09-18: Added Step 2 raw trajectory/four-action contract, minimum closure validation, and evidence artifacts.
- 2026-09-19: Added Step 3.1 model-ready sample/tensor contract, minimal real sample artifact and focused validation; formal dataset/model/training remain unopened.
- 2026-09-19: Corrected Step 3.1R History alignment, fixed typed indices/presence, real DAG capture and relation endpoints; regenerated non-locked evidence without entering Step 3.2.
- 2026-09-19: Finalized Step 3.1F History with past action/outcome, causal History-union indices, aligned historical flow/relation/DAG rows, and an observation-only audit of future action references; Step 3.2 remains unauthorized.
- 2026-09-19: Applied the bounded Step 3.1F-PATCH: Future Action now uses anchor visibility only for admissibility and the shared History-union input namespace for numeric indices; added ID↔index validation, corrected policy provenance, and tracked the audit JSON in Git.
## 2026-09-20：STEP 4.2C-A Causal Flow Ledger Feasibility Audit

- 新增 observation-only Real Event → Causal Ledger feasibility helper、builder、focused tests、合同、实施记录和源码 SHA-256/symbol provenance artifact。
- 机器 verdict=`CAUSAL_FLOW_LEDGER_PARTIALLY_FEASIBLE`：Input/Return hop events 可部分追溯；跨 hop remaining、final delivery、reroute payload ownership 仍需 hook；DepData 不由 DAG 虚构。
- 未修改 Raw/Sample/Tensor、simulator、Graph Builder、World Model、Loss、Planner、training、GPU 或 locked_test。
## 2026-09-20：STEP 4.2C-A-PATCH Existing Event → Causal Ledger Derivability

- 新增 audit-only pure replay：按 logical destination 过滤 final delivery，因果维护 E2E delivered/remaining，并验证 Input/Return multi-hop、holder transition 和 same-destination reroute。
- 明确 `transfer_row.flow_completed` 不是 logical Flow completion；真实 Step 2.4 trace 作为部分 real evidence，严格 phase replay 作为 schema-equivalent fixture。
- 机器 verdict 更新为 `CAUSAL_FLOW_LEDGER_FEASIBLE`；destination-change epoch、DepData、长期 Ledger、Raw extension 和 Graph Builder 仍未授权。
## 2026-09-20：STEP 4.2C-B Causal Flow Ledger & Raw Additive Extension

- 实现稳定 FlowID/FlowIndex、Flow/Carrying 分离、Input/Return lifecycle、E2E progress、holder、RouteRevision、clean-boundary Epoch lineage 和 DepData zero-instance guard。
- 新增独立 Raw amendment：`O_t` 只含此前已发生事件更新后的 Ledger，当前 `Y_t` 只进入 `O_{t+1}`；legacy `flow_completed` 只映射为 hop/stage completion。
- 真实 non-locked trace 覆盖 Input/Return，独立真实 trace 覆盖 Input 两跳；未真实覆盖场景明确保留为 contract fixture，不进入 Sample/Tensor 或 Graph Builder。

## 2026-09-20：STEP 4.2C-B-PATCH Logical Destination Provenance

- 修正 Raw amendment 的 next-hop-as-destination bug：Input logical destination 使用 established offload route terminal，Return 使用 Decision `return_destination_id`；旧 `target_node_id` 语义不改。
- Flow row 增加 destination source/capture phase，并新增 within-Epoch destination continuity 与普通 hop 不增 Epoch/RouteRevision 的机器约束。
- 真实两跳 Input 按单 FlowID/Epoch、固定 destination、distinct hops 和 final-hop-only E2E 验收；fake multi-hop 与语义篡改负例会令顶层 acceptance 失败。
- 未修改 simulator、Sample/Tensor、Graph Builder、模型或训练；GPU/locked_test 未使用。

## 2026-09-20：STEP 4.2C-C Stateful Flow Sample/Tensor Additive Extension

- 新增 C-B Raw → 独立 `logical_flow` History-union/target Sample/Tensor additive extension、builder、focused tests、合同/实施记录和机器 artifact。
- Flow 与 Carrying state、known inactive 与 padding、Input/Return/DepData vocabulary、train-only numeric normalization、explicit development capacity、round-trip 和 receipt tamper 均已机器化；真实低 wired capacity cross-slot trace 补齐多个 Decision 的 carrying evidence。
- 12/12 focused、4.2B/4.2A/3.3 regressions、deterministic rebuild/hash、serialize/load 和 scope checks 通过；不进入 Graph Builder、模型、Loss、Planner、训练、GPU、locked_test 或 formal Dataset。
- 下一步仅建议研究者另行授权 Definition 03 Graph Builder Contract。
# 2026-09-21：STEP 4.4 Communication Service Audit Gate

- Added a source-hashed dependency matrix and computed three-way sufficiency verdict before Structured RSSM implementation.
- Found nominal pre-outage wireless rate rule-recoverable, but actual rate depends on a random per-RB outage realization unavailable at Decision time. Wired capacity/active-flow competition are separate additive gaps.
- Verdict is `SERVICE_RESIDUAL_RESEARCH_DECISION_REQUIRED`; no residual target, World Model, training, GPU, planner, or locked-test work was started.
# 2026-09-21：STEP 5.1A Future Motion / CSI Target Contract

- 新增 additive Future Target sample/tensor contract：Vehicle delta Motion `[delta_x, delta_y, delta_z, next_speed]`、future outcome per-RB CSI、current support/RB identity alignment、component masks、wired/missing/unsupported side metadata。
- 复用 STEP 4.3B frozen train-only normalization stats，完成 normalized↔raw bridge、NPZ serialize/load、tamper checks、deterministic rebuild 和真实 non-locked development receipt；12 samples，receipt `passed=true`。
- 明确边界：不是正式 Dataset、Loss/Posterior/Metric、训练、GPU 或 `locked_test` 证据；当前模型尚未读取 Future Target。
# 2026-09-21：STEP 5.1A-PATCH Multi-Horizon Motion / Stable Slot Alignment

- 修正 horizon 2+ Motion：从固定 History anchor 的累计位移改为相邻 future frame 的 local one-step displacement，并新增缺失前一 future position component 的 mask 回归。
- Motion tensor 现在严格按 current physical input slots；future row/target-index permutation、future-only Vehicle 和 disappearing Vehicle 不再改变槽位。
- CSI 增加 current model relation slot、relation identity、endpoint input slots、type 与 RB identity 的机器验收；12-sample non-locked receipt 重建通过。

# 2026-09-21：STEP 5.1B Posterior / Loss / KL / Metric

- 新增 Motion/CSI target-only encoder、training-only posterior、target-free prior、family-wise masked MSE、冻结统计量 raw→normalized bridge、analytic KL、`L_Val` 与逐 horizon Motion/CSI metrics。
- 新增 CPU receipt：focused 5/5、finite forward/gradients、serialization reload、deterministic path 通过；12-sample non-locked development artifact `passed=true`。
- 明确 scope：`training=false`、`optimizer_step=false`、`gpu=false`、`formal_dataset=false`、`locked_test_accessed=false`、`performance_claim=false`；STEP 5.2 未开始。
# 2026-09-22 STEP 5.1B-PATCH

- 修正 Definition 05 posterior/loss/KL/metric 的逐 horizon、真实 STEP 4.4 接线、free-bits、raw-unit metric 和 receipt 语义；CPU-only，未进入训练/GPU/locked_test。
# 2026-09-22 STEP 5.1D

- Added the unified 5.1D CPU development integration entrypoint, focused tests, paired acceptance record, and generated knowledge-index updates.
- Verified full Flow Tensor package roundtrip, unified 4.3A/4.3B/4.4 rebuild, real action pairing, recursive prior/posterior/decoder path, Loss/KL/raw-unit metrics, finite gradients, and deterministic rebuild.
- Kept training, optimizer updates, GPU, formal Dataset, Planner, baseline, locked_test and performance claims closed.
## 2026-09-22 STEP 5.4

- Added `FormalTrainingInterface` and CPU-only formal-training readiness audit; formal Dataset and CUDA remain blocked/untested.

## 2026-09-23 STEP 5.6A — Mid-run record (superseded by 2026-09-24 closure)

- Added the real Formal Dataset v1 CUDA smoke path and deterministic trajectory-aware sampler evidence. H4 forward/backward, optimizer update, cross-trajectory batches, checkpoint reload, and identity rejection passed on the remote RTX 4090.
- Full 1104-window prior-only GPU validation is running in disjoint validation trajectory shards; no full-validation PASS is claimed before merge receipt.
- Formal training remains closed. Numerical training configuration is explicitly awaiting researcher decision; locked_test, baseline, Planner, and performance claims remain false.
# 2026-09-28 STEP 6.2A — Planner Objective Source & Semantics Audit

- Added a CPU audit runner/test and 13 machine-readable receipts covering deadline lifecycle, cohort, Flow/compute burden, support, throughput, effort, energy/priority boundary, field provenance, objective target semantics, baseline metric synchronization and STEP 6.2B readiness.
- Corrected the provenance matrix to distinguish source availability from actual causal exposure and removed unsupported `CAUSALLY_DERIVABLE` status.
- Recorded `PASS_WITH_READINESS_BLOCKERS`; STEP 6.2B remains blocked by missing Planner-only causal side-state, incomplete cross-hop E2E burden provenance and missing normalized Route-effort denominator.
- No scorer/ranking, candidate selection, baseline, GPU, locked-test, or closed-loop experiment was run.
## 2026-09-28 STEP 6.2A-PATCH

Reconciled current Flow E2E evidence with historical 4.2B, added exact-aligned Planner-only deadline/Return/Route side-state and a common real Flow throughput extractor, revised objective/baseline contracts, and recorded a reproduced 4.2C-C/4.4 route semantic blocker. STEP 6.2B remains BLOCKED. No trained model, Formal Dataset, checkpoint, GPU, locked_test or baseline execution changed.

## 2026-09-28 STEP 6.2A-ROUTE-RECOVERY

Repaired destination-list intermediate-hop advancement and same-destination full-path Route rule metadata without changing the frozen 11 learned action tensors. Added real two-hop cross-layer regression, legacy/patched CPU paired audit, Formal Dataset static activation audit, checkpoint identity receipt, and mandatory cross-layer semantics gate. Formal route width is one throughout; no formal multi-hop performance claim is made. Full patched validation is separately authorized work. No retraining, GPU, optimizer, locked_test, baseline, scorer, ranking or closed loop was run.
## 2026-09-28 STEP 6.2A-CLOSURE

- 接受 no-retrain checkpoint salvage，保持 best SHA 与 11 learned action tensor interface。
- 新增 Planner v1 single-hop Route admission gate 与 burden contract test；同步 closure receipts、Objective/Baseline contracts、AI_CONTEXT 和 readiness。
- 未执行 scorer、candidate ranking、baseline、closed loop、GPU、locked_test 或 patched full validation。
## 2026-09-29 — STEP 6.3B/6.3C-PATCH 恢复审计（未验收）

- 从未提交工作区复核 Comm Task 选择与 TRAIN H1 自重放，发现候选池边界与冻结合同冲突，6.3B 定向测试 3/11 失败；详情见 `docs/implementation_records/STEP_06_3BC_PATCH_COMM_TASK_SELECTION_TRAIN_SELF_REPLAY_AUDIT.md`。未提交或推送该补丁，未运行 GPU、训练或 `locked_test`。
## 2026-09-30：STEP 6.3D-3080TI-MIGRATION-QUALIFICATION

完整迁移并核对 Formal 数据/冻结 checkpoint；新增 CUDA FP32 正式矩阵执行、主机搜索状态存储和严格 resume/config 身份，冻结 batch16；CPU path 与搜索语义保持。bounded TRAIN smoke PASS；正式调参/Validation 比较/locked_test 未运行。
## 2026-10-10

- STEP 6.4J r39 收口：新增 `docs/analysis/STEP_06_4J_H4_SCOREABILITY_ROOT_CAUSE_AUDIT_20261010.md` 与实施记录。记录真实 GPU 闭环 `COMPLETED`，并明确 16/16 搜索无 scoreable H4、全部 `FALLBACK_A`，搜索优化有效性 `NOT_ESTABLISHED`。
- 只读审计确认 fixed-support future Return-birth 为源码硬边界；保留逐候选 rejection ledger 证据缺口。未启动新实验或修改科学算法。


- 2026-10-10 STEP 6.4J 精确诊断：独立统计纠正为 3744 个完整 H4 完成事件（非去重 candidate），3064 dead-end、0 scoreable；两个代表 root CPU rejection-ledger 异常耗时无产出，未将条件诊断冒充 r39 逐候选复核。
## 2026-10-11

- STEP 6.4J Raw–Model–Scorer 生命周期审计：新增只读源码/运行时身份、两个 Live Root 逐任务 ledger、全部 12 条 dev_validation Raw-only 统计、FP64/FP32 边界测试和 Return-birth 单测。确认 AirFogSim 完成后先进入 waiting_to_return，Ledger 只从显式 return route 创建 Flow，World Model route 不生新 logical Flow。未修改科学语义，未运行 GPU、训练、正式搜索或 locked_test。
## 2026-10-11：STEP 6.4K Deterministic Return Flow Shadow

新增完整 Raw → Causal Ledger replay、确定性 Return Flow Shadow 原型、冻结 World Model H1–H4 兼容性回执和独立审计。全部结果保持隔离，不修改正式模型/Planner/Scorer 语义。
2026-10-11：STEP 6.4L 完成真实 Task_5 Route setter 与 Return Flow birth 验证；真实 transfer 未发生，冻结模型新 Flow 支持和正式 Scorer 仍未通过资格门禁。

2026-10-11 STEP 6.4L-R1：新增真实 Task_5 runtime trace、Route/Comm support matrix、A/B frozen-WM v1/v2 诊断、独立 acceptance 和 focused regression。锁定 `TASK_FAIL_OUT_OF_TTI`、`TEMPORARILY_NO_SERVICE`、A fixed-support H1 rejection 与 B Shadow H4/Scorer pass；正式 Objective comparability 未建立，未改变科学语义。
## 2026-10-11 STEP 6.4M

新增 `PIJWM_STEP_06_4M_ROUTE_COMM_FLOW_DYNAMIC_STATE_CONTRACT_V1.md`、隔离参考状态机、CPU 机制 receipt 和独立验收器。真实 Task_5 的 Route/TTI/wireless 事件顺序与同根 A/B Flow birth 通过；正式动态 Flow H4 与 Scorer 可比性保持未建立/阻塞。无 GPU、训练、正式搜索或 locked_test。


## 2026-10-24 — PIJWM-WSL-CLEANUP-001

- 核实 Ubuntu WSL 2、D 盘 VHDX 与运行时 swap，精确清理两个 APT 索引缓存（113,250,795 字节）。保留其他项目、环境、科研资产和用户修改。
- 新增 docs/WSL_ENVIRONMENT.md、docs/WSL_CLEANUP_20261024.json，追加 AGENTS/AI_CONTEXT 的 WSL 预算与安全规范；/home/shen/PIJWM 仅添加说明和通过轻量标准库自检。
- 20 GiB 未达标；VHDX 压实/缩容、swap 全局配置与非 PIJWM 大目录处理待批准。未运行正式实验。


### 后续明确授权的四目录永久删除

- 根据研究者“直接删除吧，允许永久删除”，精确删除 datasets、mixed_autonomy_lab、cityflow310、pg-mad；不保证已删数据恢复，未清空 home 或删除其他项目仓库。
- 四目录去重占用 42403233792 B；ext4 即时已用净减少 42403250176 B。最新已用 3686035456 B（3.432888 GiB），Linux 20 GiB 用量预算已达成。
- VHDX 仍分配 71247593472 B、最大 1024 GiB；未压实/缩容/改配置。保留区指纹匹配，Conda base、系统 Python/Git 验证通过；更新上述环境入口、机器记录和 WSL README。未运行科研实验。


### 经研究者明确批准：Ubuntu 最大容量缩至 20 GiB

- 使用 WSL 2.6.3 原生 `wsl --manage Ubuntu --resize 20GB`，将 ext4 与 VHDX 最大容量从 1024 GiB 缩至 20 GiB；离线 API 和 Linux 块设备均确认 21474836480 B。
- 验收后 Linux 已用 3691507712 B、普通用户可用 15235899392 B；VHDX 物理仍 71180484608 B，不将上限设置冒称物理回收。
- 临时完整导出 3283066880 B、81112 成员验证通过，缩容后 home 元数据和仓库状态一致，Python/Git/base 环境可用；已清除本任务恢复副本。保留既有用户工作区，无正式实验或封存测试访问。


### 经研究者明确批准：Ubuntu VHDX 离线压实

- 根 ext4 fstrim 成功后正常停止唯一 Ubuntu，使用微软 CompactVirtualDisk（flags=0）完成离线压实，20 GiB 上限保持不变。
- VHDX 冷态实际分配由 71180484608 B 降至 4761583616 B，净减少 66418900992 B；D 盘可用快照 257250721792 B。没有把 Linux 删除和宿主回收重复相加。
- 完整短期导出 3284480000 B / 81112 成员已验证并在启动验收后清除；home 元数据、保留仓库、Python/Git/base 环境及 D 盘科研资产一致。更新环境事实和 README，保留用户原有工作区，无科研实验。


## 2026-10-24 — WSL 项目使用范围确认

- 研究者确认今后可使用 Ubuntu WSL，但项目工作仅限 `/home/shen/PIJWM`（Windows：`\\wsl.localhost\Ubuntu\home\shen\PIJWM`）及其真实子目录；代码、数据、环境、缓存、临时文件和输出均不越界。
- 仅更新仓库内 AGENTS、AI_CONTEXT、项目记忆入口和 WSL 说明；不写全局/个人记忆，不启动 WSL、不安装环境、不运行实验、不改磁盘或科研文件。保留 D 盘主项目关系与已有研究授权门。

## 2026-11-01 — Zotero文库分类、审计与索引

按当前场景上下文分类11条未分类记录，完成12条逐key批准修正（含1条错配DOI修复）；121篇各一主类、保全附件/笔记与跨项目关系。导出完整索引、3对跨项目重复待审计划、5条版本和2条贡献歧义清单，并改进全局zotero-clean及离线测试。记录：doc/literature-notes/zotero-clean/2026-11-01/CLEANUP_REPORT.md。全仓既有5项知识索引不同步保持待处理，不覆盖重建或推送。
