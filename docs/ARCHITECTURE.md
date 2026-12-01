<!-- PIJWM R2-09A 2026-10-28 -->
## 2026-10-28 — R2-09A CPU 服务/生命周期层

在 R2-08 合同层之上新增 `DeterministicCpuServiceLifecycle`。任务请求和每个特征包拥有独立 transfer 状态；服务区间使用显式速率/RB/秒，整数交付通过小数 credit 累计，RSU 固定处理和受控模拟检测在截止时间边界后由策略推进。该层不访问 AirFogSim、不改世界模型或第三方源码。
<!-- END PIJWM R2-09A -->

<!-- PIJWM R2-08 2026-10-27 -->
## 2026-10-27 — R2-08 外围合同层

隔离JSON记录/校验层只连接现有接口语义，不修改核心世界模型或原生AirFogSim。六类职责及版本策略见正式合同§5；尚无新生命周期执行器。

合同：docs/contracts/PIJWM_SCENARIO_CONTRACT_V1.md；报告：docs/implementation_records/STEP_R2_08_SCENARIO_CONTRACT_INTERFACES.md；最终验收：code/artifacts/audit/pi_jwm_r2_08_scenario_contract_20261027/final_acceptance_v2/result.json。无数据集访问、GPU、训练或locked_test；只完成任务3合同，不自动开始任务4。
<!-- END PIJWM R2-08 -->

<!-- V2U4REAL R2-07 2026-10-27 -->
## 2026-10-27 — R2-07隔离适配层增量

新增参考仿真工具外围的观测/服务诊断接口，无PI-JWM核心模型、loss、checkpoint或训练协议变更。原生内部时序与传播合同保留阻塞。

记录：docs/implementation_records/STEP_R2_07_AIRFOGSIM_TRAJECTORY_CLOCK_RADIO_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_airfogsim_r2_07_20261027/result.json。仅合成CPU，无数据集读取、GPU、训练、下载、非train访问或vendor修改；不自动启动任务3/4。
<!-- END V2U4REAL R2-07 -->

<!-- V2U4REAL R2-05B 2026-10-27 -->
## 2026-10-27 — R2-05B 感知/应用边界

新增感知合同和独立 AirFogSim 应用适配层位于 `code/src/pi_jwm/`；适配器只进入 TaskManager waiting-to-offload 队列，不调用无线 offload/RB/rate 路径。第三方 AirFogSim 源码未修改，世界模型/规划器/损失未改变。证据以 R2-05B 记录和机器回执为准。
<!-- END V2U4REAL R2-05B -->

<!-- V2U4REAL R1 2026-10-25 -->
## 2026-10-25 — 车—UAV 数据/仿真接口第一轮审计

新增独立接口审计与绝对轨迹子类；真实 AirFogSim 环境复用，第三方代码未改。新数据接入/服务未验收；不是新 PI-JWM 模型架构。

详见 [STEP_V2U4REAL_AIRFOGSIM_R1.md](implementation_records/STEP_V2U4REAL_AIRFOGSIM_R1.md)。这些条目只作导航，结论以执行证据为准。
<!-- END V2U4REAL R1 -->

> 2026-10-12 STEP6.4N 最终入口：隔离联合Domain/bridge、Input/Return活动clock、动态Flow/frozen H4和Scorer v2 CPU验收见 [实施记录](implementation_records/STEP_06_4N_DYNAMIC_RETURN_V2.md)。最终真实v10/模型wm_v5；32项v2/61项v1 PASS。正式Route仍禁用，预测可靠性及重训必要性NOT_ESTABLISHED；未使用GPU/locked_test。

<!-- STEP6.4N V2 CURRENT -->
## 2026-10-12 STEP 6.4N — 隔离动态 Return CPU 证据

隔离 v2：Return独立TTI、同隙Route+RB、动作内Flow birth/Graph/zero hidden、冻结WM H4、共同anchor DynamicScorerV2的有界机制通过。23项新专项测试与61项旧模式回归通过。正式v1 Route NOOP、旧Scorer与checkpoint不变。一个Task_5首隙完成样本不能证明预测可靠；PREDICTION_ALIGNMENT/RETRAIN_REQUIRED=NOT_ESTABLISHED，正式Route集成BLOCKED。GPU/训练/locked_test/6.4O未启动。

导航：`docs/implementation_records/STEP_06_4N_DYNAMIC_RETURN_V2.md`；合同：`docs/contracts/PIJWM_STEP_06_4N_DYNAMIC_RETURN_V2.md`；配置/源码与证据SHA：`code/artifacts/manifests/pi_jwm_step6_4n_v2_20261012/delivery_manifest.json`；原始验收：`code/artifacts/audit/pi_jwm_step6_4n_20261012_wm_v4/acceptance_v2.json`。这些索引是导航，不能代替原始证据。

---
<!-- STEP6.4H CPU CURRENT -->
## 2026-10-08 STEP 6.4H — S-CEM 预算资格：CPU 前置门

当前授权为独立 S-CEM K4/rho0.2 的 B512 vs 已有 B1024；方法不重新选择。B1024 的320份修复域原始结果与ZIP内文件逐份SHA、source/config/checkpoint身份核验PASS。新B512=0/320，名义预算163840；没有启动GPU或搜索。协议、64×5清单、独立身份、原子保存/严格恢复、六类配对、目标首差及资格门已实现；CPU检查通过后 READY_FOR_GPU_LAUNCH=true，等待研究者开启服务器并续跑。

SEARCH_METHOD=S-CEM；S_CEM_B512_QUALIFICATION=NOT_RUN；RECOMMENDED_CLOSED_LOOP_B_WM=PENDING_EVIDENCE；FINAL_CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING。6.4G Phase B=NOT_STARTED_BY_CONDITIONAL_STOP，原Stage B=NOT_STARTED/DEFERRED，历史停止门不变。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED；HYBRID_PLANNER=NOT_FROZEN；GPU=NOT_USED；locked_test=false。正式闭环仍等待预算证据与研究者决定。服务器容量、设备和无旧runner检查须在后续启动前实测，当前未探测服务器。

证据：docs/implementation_records/STEP_06_4H_S_CEM_BUDGET_QUALIFICATION.md；code/artifacts/protocols/pi_jwm_step6_4h_s_cem_budget_v1_20261008_r2/。以下6.4G及更早章节保留为此前状态，不是当前执行指令。
<!-- END STEP6.4H CPU CURRENT -->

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

以下为历史记录，旧结果仅在旧资格定义下成立。

---

## 2026-10-04 STEP 6.4E 预算决定与真实执行阻塞（当前）

STEP_6_4E=BLOCKED，CLOSED_LOOP_PRE_FORMAL_READINESS=BLOCKED。研究者正式冻结 PLANNER_V1_CLOSED_LOOP_B_WM=512，仅 MH-CEM K4/rho0.1 pure-search；B1024保留高预算参考，不声称等价/最优，6.4D后两项目标质量损失仍记录。统一fallback接口CPU合同就绪，33 focused CPU tests通过。真实TRAIN固定anchor0041、t=4.5s的非空Comm Task_1/RB0被执行前安全门拒绝：Domain仍绑定已failed的Task_1/Task_6，无本轮setter或env.step，第二场景未启动，无换动作/样本或科学失败重试。候选A可确定性准备合法当前动作但本轮真实执行未取得；候选B缺独立current behavior offer provider；C无动作终止及空域/缺字段/bridge/setter负路径通过。当前Flow支持与真实task执行条件不一致，Status=Awaiting Researcher Decision；不改Domain/Objective/Return。FINAL_FALLBACK_POLICY=RESEARCHER_DECISION_PENDING，FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，HYBRID_PLANNER=NOT_FROZEN；原Stage B=NOT_STARTED、DEFERRED / NOT_REQUIRED_FOR_CURRENT_MAINLINE；GPU=NOT_USED，locked_test=false。唯一下一动作是研究者审阅并决定一致性修复与复验范围；不自动开跑。

证据：`code/artifacts/protocols/pi_jwm_step6_4e_comm_fallback_v1_20261004/10_pre_formal_readiness_receipt.json`；`docs/implementation_records/STEP_06_4E_BUDGET_COMM_FALLBACK_CLOSURE.md`。以下为历史状态，较早预算待决定或机制PASS不覆盖本轮阻塞。

---

## 2026-10-03 STEP 6.4B 最小闭环真实反馈验收（当前）

STEP_6_4B=PASS，TWO_CYCLE_REAL_FEEDBACK_SMOKE=PASS，CLOSED_LOOP_MECHANISM_READINESS=PASS。固定TRAIN fixture、MH-CEM K4/rho0.1、CPU FP32 batch1、B64：仅执行首轮winner第一动作，仿真0.6→0.7秒，真实新观测重建state/graph/current posterior并完成第二次规划；下一轮root不是上一轮预测。两轮各64独特转移（合计128）；另保留一次动作执行前回执异常的64次尝试，实际总计192。live tensor/deadline、旧搜索不变性、防未来泄漏及参数/归一化不变全部PASS。SEARCH_METHOD=MH-CEM仍仅pure-search backbone；READY_FOR_BUDGET_CALIBRATION=true只是机制就绪，不是运行授权。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，FINAL_FALLBACK_POLICY=NOT_FROZEN，HYBRID_PLANNER=NOT_FROZEN；future Return-birth fixed-support limitation保持。Stage B=NOT_STARTED，GPU=NOT_USED，locked_test=false。唯一下一动作是研究者审阅并单独授权预算校准协议，不自动运行。

记录：`docs/implementation_records/STEP_06_4B_MINIMAL_CLOSED_LOOP_TWO_CYCLE_SMOKE.md`；独立验收：`code/artifacts/protocols/pi_jwm_step6_4b_two_cycle_smoke_v1_20261003/13_final_acceptance.json`；合同：`docs/contracts/PIJWM_STEP_06_4B_LIVE_CLOSED_LOOP_SMOKE_V1.md`。以下为历史记录，其中“当前”仅表示记录时点。

---

## 2026-10-03 STEP 6.4A 闭环前就绪审计（当前）

STEP 6.4A审计完成（审计证据PASS），CLOSED_LOOP_READINESS=BLOCKED。SEARCH_METHOD=MH-CEM仍只为pure-search backbone，非最终hybrid。局部链路7 IMPLEMENTED/3 PARTIAL/5 MISSING；缺live history-only输入/belief/sidecar、winner动作序列/首动作及真实ID执行桥、研究者fallback和latency决定、两轮真实反馈MH证据。MH B1024搜索median90.506/P90 204.916/P95 284.152/max421.701秒；仿真slot0.1秒不是墙钟deadline，DECISION_LATENCY_REQUIREMENT=UNRESOLVED，尚无在线执行证据。Stage B用途由研究者冻结为online-budget trade-off，不能重选算法；A约30.46–41.85h、B NEW PROPOSAL约10.26–14.06h、C NEW PROPOSAL约1.54–2.11h，仅成本情景。4090_MIGRATION_NOT_YET_JUSTIFIED。Stage B=NOT_STARTED，GPU=NOT_USED，locked_test=false。唯一下一动作研究者确定fallback及decision latency模式，再授权最小接口集成；不自动运行实验。



记录：`docs/implementation_records/STEP_06_4A_CLOSED_LOOP_READINESS_STAGE_B_PURPOSE_FREEZE.md`；机器审计：`code/artifacts/protocols/pi_jwm_step6_4a_readiness_v1_20261003/06_go_no_go_receipt.json`。下方为历史状态，不能用Stage A PASS替代闭环readiness。

---

# PI-JWM 架构说明

> 2026-09-30 STEP 6.3D-PREFLIGHT-PATCH：新增静态同层哈希 Objective 资格修正；正式 32/64 清单和 96 个精确 sidecar 作为后续比较输入。CPU 批量一步转移与串行共用 6.1 动作适配、冻结 `model.one_step` 和确定性规则，通过 6.3C `evaluate_batch` 逐 unique transition 计费。真实 TRAIN batch 1/4/8/16 的一步/H4 等价已核验；搜索方法、Grammar、Objective 未改。详见 Patch 实施记录。

> 2026-09-29 STEP 6.3B/6.3C-PATCH：当前/预测状态中已有无线 Flow 唯一绑定出 `E_comm(t)`，候选语法从中选 `S_comm(t)`，并按 TRAIN 对应 Comm 结构已见的选中任务数准入；未选任务保持在状态中。CandidateDomain 用同一规则计数/惰性枚举，每步模型推演后重新构造。原始 TRAIN 与投影动作在审计脚本中分存；Route、Comp/Mob、模型和 Objective 的既定边界不变。

> 2026-09-28 STEP 6.3A：候选支持审计确认 Comp 可以由现有 causal CPU inner rule 重建；Formal TRAIN 的联合/时序签名不支持独立 Comm/Comp/Mob 因子化。该证据尚未冻结任何搜索算法。

> 2026-09-28 STEP 6.2B-PATCH：6.0C Planner v1 gate 只接受空 Route family，11 张量 adapter 编译为缺席哨兵；4.4 learned Route encoder 和多跳确定性能力保留。6.2B scorer 消费已给定 H1–H4 trace，候选方法与闭环未实现。下方单跳 Route 是历史 6.2A-CLOSURE 边界。

> 2026-09-28 STEP 6.1：同一 Formal Validation current Sample/Tensor/Graph/Raw 控制侧状态 → 一次 Encoder/current posterior mean → 候选各自克隆同一 state/graph/latent → 每步用预测 state 调用本模块 `compile_candidate_step`/正式 `build_action` → 4.4 `one_step` prior-only 递归 H4。仅 CPU 机制预检；没有评价、选择或闭环。

> 2026-09-28 STEP 6.2A-CLOSURE：4.4 multi-hop deterministic capability remains in code, while Planner v1 Route admission is restricted to one direct node in `FORMAL_DATASET_SINGLE_HOP_SUPPORT_V1`; learned tensor interface is unchanged.

> 2026-09-26 STEP 6.0C：6.0A 通用候选 → 当前 Raw 静态容量/UAV 控制侧状态 → 每时隙预算与六档域验证 → 原 `build_action` 编译。控制侧 H4 更新不是 World Model rollout；详见 `contracts/PIJWM_STEP_06_0C_PLANNER_ACTION_DOMAIN_V1.md`。

> 2026-09-26 STEP 6.0B：静态 CPU 容量经 Raw→Sample→Tensor→Graph 保留，动态可用量没有可靠字段。UAV 控制在仿真器直接更新位置，未见硬数值限幅；6.0A Candidate gate 不变。详见 STEP 6.0B 实施记录。

> 2026-09-26：STEP 6.0A 新增 CPU 静态 Candidate 结构与编译器，包装正式 Trainer 的 `build_action`。Search/Learned/Hybrid 仅有统一接口和开发 stub；没有 World Model 候选 rollout/评价。5.6B 远端正式训练是独立线路。

> 本文解释当前代码和证据中的架构，不重新设计研究方法。若本文与代码、冻结协议或机器产物冲突，以后者为准。
> 2026-09-23：下文保留 Step 1/历史协议说明；STEP 5.5 已用 60 条真实 trajectory 接通 H2/L4 五类 formal package 与 CPU H4 training-interface smoke。该证据不能称为正式训练、GPU runtime 或性能结果。

## 当前 Definition 05 训练边界（STEP 5.0）

研究者已冻结目标架构；STEP 5.2 已把 STEP 4.3B encoder、STEP 4.4 RSSM/decoder 与 family-specific training-only target encoder 接入 CPU development loop。Motion/CSI 使用独立 component-mask-normalized MSE，Vehicle/Comm latent 使用分族解析 KL；不使用 learned observation variance、latent overshooting、KL balancing 或 Flow/Task/DAG 辅助 loss。训练计划由 posterior warmup 转到 prior-dominant 的 `1→2→4→L` horizon，验证始终 prior-only。

STEP 5.5-PATCH 只扩展数据消费架构：完整 Formal Dataset index 选择 60 个 trajectory shard 中 batch 所需的文件，并按同一 sample ID 切取 Sample/Tensor/Graph/Target；原 Encoder/RSSM/loss 结构不变。旧 `runtime/` 1+1 mini smoke 与 full-shard CPU 路径分别记录。Future Return birth 只进入 target-side fixed-support accounting，不进入 current graph/input。

STEP 5.1A-PATCH 已在 additive target namespace 中把 Motion 修正为 multi-horizon local one-step delta，并固定到 current physical input slots；future per-RB CSI 显式绑定 current model relation slots。5.1B/5.1D 已闭合 loss、posterior teacher、KL、metric 与 paired integration；5.2 已实现配置化 curriculum、optimizer/checkpoint 和 prior-only validation。当前仍仅为 8/4 development CPU smoke，不是正式训练；旧训练器的 staged base-freeze 与旧综合 loss 不属于当前架构。

### STEP 5.1A Future Target 边界

`code/src/pi_jwm/step5_1a_motion_csi_target_contract_v1.py` 从真实 non-locked development sample 与 raw future outcome 构造 `[p_(t+k)-p_(t+k-1), next_speed]` Motion target，以及按 current model communication slot 和 RB identity 对齐的 future CSI target。Motion entity 轴固定使用 `input_entity_index["physical"]`；position delta 只除以冻结 position std，speed/CSI 复用冻结 train-only mean/std。wired、缺失 CSI、invalid relation 和 unsupported future structure 保留身份并使用独立 mask/side metadata。该 target 已由 5.1B/5.1D 的 posterior/loss 路径读取；12 个样本和 receipt 仍只是 development 合同证据，不是正式 Dataset 或性能结果。

## 1. 要解决的问题

PI-JWM 研究的是一个同时包含物理网络和信息网络的动态系统。设备会移动，通信链路会变化，任务数据会传输和计算，资源动作会反过来影响后续状态。因此目标不是只预测一个信号，而是学习：

> 在过去状态和未来已知动作条件下，物理实体、数据流和任务如何共同演化。

最终的规划目标是让候选动作分别经过世界模型推演，再比较未来任务结果、代价和风险。当前 active workflow 已切换为新定义 Step 1 审计；旧 P4 只保留历史证据含义。

## 2. 数据对象

### 当前已冻结的 Raw 边界

Step 2.4 已冻结 `Decision -> Action -> Execution -> Outcome -> next Decision` 的真实采集层；Step 3.2/3.3 已冻结当前最小 Dataset/Tensor。STEP 4.2A 已以独立版本链输入化 position、wireless CSI、wired typed relation、CPU static capability、部分 Task current state 和 typed Task-Agent relation；PATCH 明确 relation validity 独立于 CSI feature observability。STEP 4.2C-B 已在独立 Raw amendment 中实现 stateful Flow：Input logical destination 来自 established route terminal，Return 来自 `return_destination_id`；`target_node_id` 仍是当前 action/carrying-hop target，不能充当 end-to-end destination。真实 Input 两跳已证明普通 hop advancement 不改变 FlowID/Epoch/RouteRevision。STEP 4.2C-C（含 PATCH）已将 C-B Flow/Carrying 贯穿独立 Sample/Tensor，并冻结 presence-aware normalization、四组全字段 semantic equality 与 target carrying future-ground-truth namespace；Physical topology 与 graph builder 尚未实现。CPU capacity 不等于 allocation、actual service 或 dynamic available CPU。

### 新定义 03 的已冻结映射（尚未实现）

- Physical Node：现实实体的 position/motion；Physical relation：relative position/distance/motion。
- Information Nodes：Agent + Task；Relations：directed Comm、Task→Agent 的 Src/Host/Exec/Ret、directed multiedge Flow、Task→Task DAG。
- vehicle/UAV/RSU 同时具有 Physical + Info identity；edge/cloud 的 Physical membership 待研究者决定。
- CSI/rate/RB/task activity 不得作为 Physical relation feature；过去 hop service 不得作为 current Flow remaining state。
- Source of truth：`docs/contracts_PIJWM_PI_GRAPH_OBJECT_FIELD_RELATION_MAPPING_V1.md`。当前不具备直接实现 graph builder 的数据条件。

### 旧协议物理图（Historical / Archived）

- 物理节点：车辆、无人机、RSU、边缘服务器、云节点等。
- 物理边：有向通信链路。
- 当前物理边 5 维状态：`distance`、`csi_mean`、`rate_sum`、`active_task_count`、`allocated_rb_count`。
- 节点主状态包含位置、速度/加速度、CPU、存储等字段；实体级运动合同另外使用由历史位置因果计算的三维速度和加速度。

### 旧协议信息图（Historical / Archived）

- 信息节点：附着在活动物理节点上的通信/计算代理。
- 信息边：任务输入流、结果回传流和有显式 payload 的依赖数据流。
- 正式张量中以 `flow_state` 表示，5 维状态为 `total_data`、`remaining_data`、`delivered_cumulative`、`delivered_this_slot`、`age`。
- 信息流保存端点、任务索引和逐时隙承载它的物理边；它不是物理边的别名。

### 任务和动作

- 任务状态包含任务规模、回传规模、计算量、剩余 deadline、优先级、传输/计算/时延等字段。
- 动作独立记录卸载、RB、回传和 RB 数量/比例；CPU 分配由统一规则层执行。
- 采集器先检查端点、任务生命周期、DAG、RB 范围、冲突和有线/无线规则，再调用仿真器执行。

## 3. 时间和预测

- 历史窗口：8 个时间步。
- 预测窗口：20 个时间步。
- 未来动作作为条件输入。
- 运动特征使用因果 backward difference，不读取未来位置。
- train、validation、calibration 使用正式非锁定数据；`locked_test` 尚未访问。

## 4. 模型链路

### 4.1 双图确定性底座

`formal_dual_graph_world_model_v1.py` 分别编码节点、物理边、信息代理、数据流和任务的历史表示，并通过以下关系传递消息：

- 节点—物理边；
- agent—flow；
- 任务 DAG；
- agent—物理节点附着；
- flow—物理边承载；
- 任务—执行节点。

未来动作被分发到受影响的任务、节点和代理。规则层负责容量、服务量、剩余数据、任务生命周期和 DAG 释放等可解释递推。

### 4.2 实体级 RSSM

`formal_entity_aligned_rssm_world_model_v1.py` 在确定性双图表示上维护实体级随机动力学：

- node：节点状态和运动残差；
- physical edge：逐边链路修正；
- flow：数据流变化；
- task：任务生命周期和 DAG 变化。

训练时 posterior 可以读取目标实体；部署和正式评价只能使用 prior。这样可以检查训练目标是否泄漏到预测，同时避免把所有实体压成一个全局随机向量。

### 4.3 训练目标

`formal_world_model_loss_v1.py` 组合状态 NLL、状态 MAE、存在性/事件、生命周期/DAG、系统指标、KL、teacher reconstruction 和 overshooting。当前正式协议采用两阶段训练：

1. 训练确定性 base 20 个 epoch；
2. 冻结 base，只训练实体级 RSSM，最多 40 个 epoch，按 `p4_gate_aware_v1` 选择 checkpoint。

## 5. 旧协议训练和验收入口（Historical / Archived）

| 层 | 文件 |
| --- | --- |
| 正式 tensor | `code/artifacts/formal_tensor/pi_jwm_v4_tensor_v5_causal_motion_h20_unlocked_20260906/` |
| 冻结协议 | `code/artifacts/protocol/pi_jwm_p4_entity_rssm_frozen_protocol_20260906_v2/protocol.json` |
| GPU runner | `code/scripts/run_formal_dual_graph_gpu_train_v1.py` |
| 一致性审计 | `code/scripts/run_formal_entity_aligned_rssm_consistency_audit_v1.py` |
| batch probe | `code/scripts/run_formal_p4_entity_rssm_gpu_batch_probe_v1.py` |
| 第一枚单 seed 验收 | `code/artifacts/audit/pi_jwm_p4_entity_rssm_seed_20260831_acceptance_20260908/single_seed_acceptance.json` |
| 第二枚单 seed 验收 | `code/artifacts/audit/pi_jwm_p4_entity_rssm_seed_20260830_acceptance_20260909/single_seed_acceptance.json` |
| 延后训练接口 | `docs/registries/deferred_work.json`；只登记，不授权自动启动 |

## 6. 旧 P6 规划器的真实边界

`formal_candidate_rollout_planner_v1.py` 已实现“每个合法候选都送入动作条件世界模型、提取未来状态/任务/代价/风险并选择首动作”的机制骨架，但目前缺少冻结的正式候选生成器、领域合法性集合、风险目标、最终 RSSM 闭环接入和真实执行反馈。因此它是机制原型，不是已完成策略器，也不能写成 P6 已完成。

## 7. 当前不应做的架构解释

- 不把 AirFogSim 叫作 PI-JWM 框架。
- 不把信息边写成物理边的别名。
- 不把单 seed 通过写成最终性能结论。
- 不把执行 sentinel、短 smoke 或 checkpoint 名称写成方法验收。
- 不把只读取 belief 的策略叫作候选动作世界模型规划器。
## Planner objective causal side-state (2026-09-28)

The Planner-only Task/Route side-state is separate from the trained Encoder/RSSM. It carries a decision-aligned deadline and known Return/control metadata. It detects route divergence; it does not modify predicted tensors. Current 4.2C-C route arrays omit the holder but 4.4 cross-hop indexing assumes it, so multi-hop objective readiness is blocked pending an authorized repair.
2026-09-30 执行更新：正式 6.3D matrix runner 可用 RTX 3080 Ti CUDA FP32，复用原一步推演、预算计数与固定预算求解；搜索状态移至主机内存以控制显存，CPU path 保留。冻结 batch16，resume 严格绑定执行身份。科研方法定义未改变。
