<!-- PIJWM R2-09A 2026-10-27 -->
## 2026-10-27 — R2-09A 确定性服务数据流

R2-08 的 `PerceptionTask`/`FeaturePacket` 进入自有 CPU 引擎后，任务请求和每个包分别累计。服务区间按有效 RB 速率计算理论 byte 容量；模拟交付是带小数 credit 的整数 byte 回执，二者不合并。请求完成后才允许包服务；包完整后进入固定 RSU 处理，检测只接受受控桩并标成 synthetic。引擎按 `packet_id` 保持状态，`fixed_spatial_block` 只携带块ID/合同，不执行切块、重组或融合。

证据：`code/src/pi_jwm/deterministic_cpu_service_lifecycle_v1.py`、`code/tests/test_deterministic_cpu_service_lifecycle_r2_09a.py`、`code/artifacts/audit/pi_jwm_r2_09a_deterministic_cpu_service_20261027/result.json`。
<!-- END PIJWM R2-09A -->

<!-- PIJWM R2-08 2026-10-27 -->
## 2026-10-27 — R2-08 时间与来源合同

观测、任务生成、准备ready、截止、动作与服务区间、输出/完成分别记录。秒/byte统一，Mbps显式换算；容量记录delivered=null。PerceptionResult只接受外部完整输入声明，合成手写回执不是真实交付。未来事实/标签禁止在线引用，预测另记发出时刻。

合同：docs/contracts/PIJWM_SCENARIO_CONTRACT_V1.md；报告：docs/implementation_records/STEP_R2_08_SCENARIO_CONTRACT_INTERFACES.md；最终验收：code/artifacts/audit/pi_jwm_r2_08_scenario_contract_20261027/final_acceptance_v2/result.json。无数据集访问、GPU、训练或locked_test；只完成任务3合同，不自动开始任务4。
<!-- END PIJWM R2-08 -->

<!-- V2U4REAL R2-07 2026-10-27 -->
## 2026-10-27 — R2-07瞬时服务与交付分开

显式合成秒→绝对TrafficManager快照→env.step→核对步后实体/格号/观测时间→按当前ID解析V2I/U2I速率与激活掩码→条件性单时隙bit/byte容量。容量不是已交付字节；没有跨时隙累计、包完成或截止时间逻辑。原生步内时刻仍错位，真实数据时间仍未建立。 原生trans_data数值为Mbit，payload字节长度尚未映射到原生task_size；该任务4单位合同仍BLOCKED。

记录：docs/implementation_records/STEP_R2_07_AIRFOGSIM_TRAJECTORY_CLOCK_RADIO_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_airfogsim_r2_07_20261027/result.json。只用合成CPU输入，无数据集读取、GPU、训练、非train访问、下载或vendor修改；任务3/4本轮NOT_RUN，不自动启动。
<!-- END V2U4REAL R2-07 -->

<!-- V2U4REAL R2-06 2026-10-27 -->
## 2026-10-27 — R2-06 相机元数据与图像分开

R2-02完整包目录经本轮包SHA重核继承：RGB=0；16键的32份Ouster YAML中共64组相机K/E，2份真实YAML锚点匹配。元数据/相同文件key不等于图像、曝光同步或投影通过；PCD的rgb字段不是图像文件。原64文件不变，无标签/坐标/时间写回。

实施记录：docs/implementation_records/STEP_R2_06_V2U4REAL_RGB_LIDAR_MODALITY_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_r2_06_20261027/result.json。仅train/CPU审计；GPU、训练、模型推理、validation/test/locked_test和新下载均未执行。
<!-- END V2U4REAL R2-06 -->

<!-- V2U4REAL R2-05B 2026-10-27 -->
## 2026-10-27 — R2-05B 实际数据→感知→应用层数据流

数据流为：固定 `train/2025-07-18-12-53_2/1752814590.2` 两端 PCD/YAML → 复用严格读取器 → `PerceptionFrame`（原始帧键、传感器、有限 XYZ、`dataset_native_unverified`）→ `MockPerception.geometry_envelope_v1` → 严格 `DetectionResult`（`center_xyz_length_width_height_yaw`）→ canonical JSON payload → AirFogSim `TaskManager` waiting-to-offload 队列。方案 B 标签只作为独立来源追溯，不进入预测。

`airfogsim` conda CPU smoke 两次重复通过：每次两个任务在队列中、一步 `AirFogSimEnv.step` 后队列仍为1，四类通信 `data_size` 均为0；因此软件接入/任务记录 PASS，真实无线交付 `BLOCKED_NOT_ATTEMPTED`。AirFogSim 原生 `task_lifecycle_state` 可能显示 `finished`，以自有 `application_task_state=waiting_to_offload` 和队列回执为准，不把它当作交付证据。物理坐标和真实时钟不在此流中推断。

证据：`code/artifacts/audit/v2u4real_r2_05b_20261027/airfogsim_cpu_smoke_20261027/`；接口模块：`code/src/pi_jwm/v2u4real_perception_interface_v1.py`、`v2u4real_airfogsim_adapter_v1.py`。
<!-- END V2U4REAL R2-05B -->

<!-- V2U4REAL R2-05A 2026-10-27 -->
## 2026-10-27 — STEP R2-05A 感知基线审计（草案待审）

只读链路审计发现：converter方案B与原生early/intermediate首次优先不同；原生Car-only；converter lwh与模型hwl不能混用。无生产适配或正式标签生成。

实施记录：docs/implementation_records/STEP_R2_05A_V2U4REAL_BASELINE_DATA_EVAL_AUDIT.md；草案：docs/contracts/PIJWM_PERCEPTION_BASELINE_DATA_EVAL_CONTRACT_DRAFT_V1.md；机器证据：code/artifacts/audit/v2u4real_r2_05a_20261027/result.json。未用GPU/locked_test/训练/推理服务；无正式标签写回。
<!-- END V2U4REAL R2-05A -->

<!-- V2U4REAL R2-04C 2026-10-27 -->
## 2026-10-27 — STEP R2-04C 官方标签合并规则冻结

方案B已由研究者明确选择并冻结：同ID冲突时UAV覆盖车辆，车辆独有和UAV独有对象保留。该规则是implementation-faithful policy，不声称与论文所有文字一致。五帧内存模拟通过，原始YAML未写回；不启动R2-05、GPU或locked_test。

R2-04C冻结隔离支路：两端YAML→固定官方键语义的内存合并→逐对象来源追溯；不写正式标签、不进入检测器或训练。

详见 [R2-04C实施记录](../docs/implementation_records/STEP_R2_04C_V2U4REAL_LABEL_MERGE_POLICY.md) 和正式合同 `docs/contracts/PIJWM_V2U4REAL_LABEL_MERGE_POLICY_V1.md`；机器结果 `code/artifacts/audit/v2u4real_r2_04c_20261027/result.json`。
<!-- END V2U4REAL R2-04C -->

<!-- V2U4REAL R2-04B 2026-10-26 -->
## 2026-10-26 — STEP R2-04B 五帧内部几何审计完成

R2-04B 固定五帧20文件身份/读取及官方变换数学检查5/5通过；8次同ID中心距离0.129–1.113代码单位，尺寸跨端存在稳定差异，仅支持有限内部一致性。真实物理对齐NOT_ESTABLISHED；无GPU/locked_test/回放/训练/ICP。

隔离支路为五帧发布PCD/YAML→官方pose/list矩阵→全点数值检查/同ID中心与原尺寸比较/统一BEV；没有进入感知服务、仿真或训练。各帧为各自车辆局部系，不共用静止世界原点。

详见 [R2-04B 实施记录](../docs/implementation_records/STEP_R2_04B_V2U4REAL_MULTI_FRAME_COORDINATE_CONSISTENCY.md)；实测以 `code/artifacts/audit/v2u4real_r2_04b_20261026/result.json` 为准。坐标合同已分层记录，但轴向/标定/物理时钟未独立核验；不自动开放R2-05。
<!-- END V2U4REAL R2-04B -->

<!-- V2U4REAL R2-04A 2026-10-26 -->
## 2026-10-26 — STEP R2-04A 单帧数学诊断完成，物理对齐未建立

固定 train 单帧 1752814590.2 的官方 list/list 相对变换及全点正逆/距离检查 PASS；标注仅 official_code_interpretation_only，真实物理对齐 NOT_ESTABLISHED。无 GPU、locked_test、回放或训练。

隔离诊断支路：固定 PCD/YAML → 严格读取 → 固定官方 pose/list 矩阵 → float64 全点检查与 BEV；没有进入仿真、通信服务或训练数据流。

详见 [R2-04A 实施记录](../docs/implementation_records/STEP_R2_04A_V2U4REAL_SINGLE_FRAME_GEOMETRY.md)；原始证据 `code/artifacts/audit/v2u4real_r2_04a_20261026/result.json`。先前 R2-03 的“未执行真实变换”仅描述其历史时点；本轮新授权只完成有限诊断，没有解除 R2-04 物理验收阻塞。
<!-- END V2U4REAL R2-04A -->

<!-- V2U4REAL R2-03 2026-10-26 -->
## 2026-10-26 — V2U4Real 数据合同（总体 BLOCKED）

16 个候选文件键的车辆/UAV Ouster PCD 与 YAML 均能读取；共同 stem 仅是发布文件键，不证明物理同步。32 份 YAML 和 PCD 均未提供可恢复的原始采集时钟。只能建立排序索引；`index × 0.1 s` 若用于接口冒烟，必须标作名义 10 Hz 仿真假设。字段约束、逐键状态与重复 PCD 见 [R2-03 实施记录](../docs/implementation_records/STEP_R2_03_V2U4REAL_DATA_CONTRACT_AUDIT.md)。
<!-- END V2U4REAL R2-03 -->

<!-- V2U4REAL R2-02 2026-10-26 -->
## 2026-10-26 — V2U4Real 完整真实样本准备（总体 BLOCKED）

R2-02 实际数据流：固定版本单场景两整包 SHA → 流式目录 → 16 个 key 的两端 Ouster/YAML 原字节 → 原 R1 严格读取器 → 字段/重复/资格分层清单。64 文件可读，物理配对合格 0；时间映射/真实变换 NOT_RUN。

详见 [R2-02 实施记录](../docs/implementation_records/STEP_R2_02_V2U4REAL_COMPLETE_SAMPLES.md)；结论以实际文件和机器审计为准。
<!-- END V2U4REAL R2-02 -->

<!-- V2U4REAL R2-01 2026-10-26 -->
## 2026-10-26 — 真实训练数据与官方资料准备

R2-01 实际数据流：固定官方 HF 训练包各 1 MiB 前缀 → 两个完整首成员 → 复用 R1 严格 XYZ/目录审计。一个 frame key、车辆 M1 与 UAV Ouster；不是已核验共同 Ouster/YAML 配对。物理时间单位/原点及数值标定仍缺失，未执行时间映射或真实坐标变换。

详见 [R2-01 实施记录](../docs/implementation_records/STEP_R2_01_V2U4REAL_DATA_PREPARATION.md)；本条仅作导航，以原始文件、来源和审计为准。
<!-- END V2U4REAL R2-01 -->

<!-- V2U4REAL R1 2026-10-25 -->
## 2026-10-25 — 车—UAV 数据/仿真接口第一轮审计

实际链路仅为人工公共坐标位姿 → 独立 TrafficManager 子类 → 真实 env.step → 实体/网格 → 原生信道与指定 RB 速率。V2U4Real 原始帧 → 真实时间/坐标合同仍 BLOCKED；没有特征包服务、检测器或训练轨迹生成。100 ms 仅人工配置，未证实是数据实际周期。

详见 [STEP_V2U4REAL_AIRFOGSIM_R1.md](../docs/implementation_records/STEP_V2U4REAL_AIRFOGSIM_R1.md)。这些条目只作导航，结论以执行证据为准。
<!-- END V2U4REAL R1 -->


<!-- STEP6.4N JOINT CLOSURE -->
## 2026-10-12 — STEP 6.4N 联合入口补验完成

补齐隔离 DynamicCandidateDomainV2、Route/Comm/Comp/Mob 整体校验和真实提交、已有 returning 合法资格、Input 零服务活动clock及预测TTI终止返回/硬拒绝。32项v2测试、61项旧v1回归和Gate1–3独立重建PASS。当前最终真实证据为 `code/artifacts/audit/pi_jwm_step6_4n_20261012_v10/`，冻结模型为 `code/artifacts/audit/pi_jwm_step6_4n_20261012_wm_v5/`；较早v5/wm_v4保留为历史。单真实Root/H≤4；参数不变。正式v1仍EXPLICIT_NOOP_ONLY；预测可靠性/重训必要性NOT_ESTABLISHED、正式集成BLOCKED。未用GPU/locked_test/训练/正式搜索/6.4O。下一动作仅研究者审阅本Step。

<!-- STEP6.4N V2 HISTORICAL BEFORE JOINT CLOSURE -->
## 2026-10-12 STEP 6.4N — 隔离动态 Return CPU 机制

STEP 6.4N 的隔离 opt-in v2 CPU 机制已实现：Return 独立活动时钟、真实同隙 Route+RB、首步动作触发官方 Ledger Flow birth、共同 anchor 动态 slot/Graph/zero hidden、冻结 WM H1–H4 和 DynamicScorerV2。正式 v1 Route=EXPLICIT_NOOP_ONLY、旧 Scorer/Grammar/Domain/bridge、checkpoint 与 normalization 保持不变。Task_5 同根四分支 Gate 1 和双候选 Gate 2/3 通过；只是一条真实 root 的机制证据。预测可靠性 NOT_ESTABLISHED，正式 Route 集成 BLOCKED，是否需要重训 NOT_ESTABLISHED。GPU/训练/B512/正式S-CEM/baseline/locked_test/6.4O 均未启动。

原始证据：`code/artifacts/audit/pi_jwm_step6_4n_20261012_v5/`、`code/artifacts/audit/pi_jwm_step6_4n_20261012_wm_v4/`；合同：`docs/contracts/PIJWM_STEP_06_4N_DYNAMIC_RETURN_V2.md`；实施记录：`docs/implementation_records/STEP_06_4N_DYNAMIC_RETURN_V2.md`。唯一建议下一动作：研究者审阅本 Step 的预测误差与正式集成缺口；不自动运行下一阶段。

以下内容为此前记录，不覆盖本轮边界。

---

<!-- STEP6.4J CURRENT -->
## 2026-10-10 STEP 6.4J 当前状态

当前最终冻结为 r23，execution_config_id=103bca16ef006869fe4da1af5f3402481c5a549ca6166bcd5e15ba9d6906fbfc。4 次真实 env.step、2 条 episode、每条 2 个 fresh root，History/真实 post-step outcome 独立审计 PASS；GPU、正式 Pilot、baseline、Hybrid、locked_test 未运行。协议部署 SHA verifier PASS，Git 同步后 READY_FOR_GPU_LAUNCH=true。

<!-- STEP6.4I CURRENT -->
## 2026-10-09 STEP 6.4I — Pure-search正式闭环CPU准备

STEP_6_4I=PASS（仅CPU正式闭环准备）；SEARCH_METHOD=S-CEM，K=4/rho=0.2；FINAL_CLOSED_LOOP_BUDGET=512，PLANNER_V1_CLOSED_LOOP_B_WM=512，H=4。研究者本轮明确接受6.4H所见Effort质量损失换取计算节约；B1024保留参考，不声称等价/最优，不冻结hybrid预算。Route=EXPLICIT_NOOP_ONLY；fallback=CURRENT_DOMAIN_A_ELSE_FAIL_CLOSED_C_V1（一次A失败即C，无重试）；同步暂停仿真、非实时。

独立CPU真实S-CEM机制：固定TRAIN anchor0003，engineering-only B64/batch1，两次winner第一步真实执行0.6→0.7→0.8s；每次实际64 unique transitions、13个不同可评分H4。第二root由新真实观测/History/后验重新构建，未复用预测root，模型与TRAIN normalization不变。固定TRAIN anchor0041注入NO_SCOREABLE_H4，canonical fallback A经同桥真实执行4.5→4.6s一次；不是搜索性能结论。74项focused CPU tests通过，覆盖空域、缺字段、bridge/setter/step异常、部分写入、重复决策保护、Return支持与Future Target poison。

CLOSED_LOOP_PRE_FORMAL_READINESS=READY_FOR_PROTOCOL_REVIEW；真实CPU链READY，通用episode组件已测试，live CUDA provider=IMPLEMENTED_NOT_GPU_VERIFIED。正式episode来源/数量/seed/长度、指标分母、timeout及baseline仍待研究者批准；GPU_LAUNCH_AUTHORIZED=false，READY_FOR_GPU_LAUNCH=false。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED；HYBRID_PLANNER=NOT_FROZEN；Stage B=NOT_STARTED/DEFERRED；GPU=NOT_USED；locked_test=false。

证据：docs/implementation_records/STEP_06_4I_PURE_SEARCH_CLOSED_LOOP_PREPARATION.md；docs/contracts/PIJWM_STEP_06_4I_FORMAL_CLOSED_LOOP_PROTOCOL_DRAFT_V1.md；code/artifacts/protocols/pi_jwm_step6_4i_closed_loop_readiness_v1_20261009_r2/15_acceptance.json。唯一下一动作：研究者审阅Protocol Draft，批准最小GPU pilot与首个live CUDA资格检查。本轮停止。以下较早内容均为历史时点，旧pending不覆盖本轮明确接受预算决定。

实际_capture→history_tensor（target容量0）→TRAIN归一化→双图/state→当前posterior→S-CEM→winner第一动作或A/C→当前资格validate_command→旧setter→一次env.step→fresh observation。指标Task getter仅评价层，不进入Planner。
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

因果current state/raw observation →共同Task lifecycle/completed predicate→唯一活跃无线绑定→Domain/grammar→同winner桥validate_command→原Comm setter→真实env一步→fresh observation。非空Comm和fallbackA各独立4.5→4.6s。传输event仅outcome；Future Target poison当前输入/动作不变。

证据：`docs/implementation_records/STEP_06_4F_COMM_ELIGIBILITY_RECONCILIATION.md`；`code/artifacts/protocols/pi_jwm_step6_4f_comm_eligibility_v1_20261004/09_final_acceptance_receipt.json`；`code/artifacts/protocols/pi_jwm_step6_4f_comm_eligibility_v1_20261004/07_formal_search_evidence_reuse_assessment.json`。历史6.4E BLOCKED及旧搜索accepted状态仅在旧定义内保留。

以下为历史状态，旧PASS不代表新资格定义下已经重新验证。

---

## 2026-10-04 STEP 6.4E 预算决定与真实执行阻塞（当前）

STEP_6_4E=BLOCKED，CLOSED_LOOP_PRE_FORMAL_READINESS=BLOCKED。研究者正式冻结 PLANNER_V1_CLOSED_LOOP_B_WM=512，仅 MH-CEM K4/rho0.1 pure-search；B1024保留高预算参考，不声称等价/最优，6.4D后两项目标质量损失仍记录。统一fallback接口CPU合同就绪，33 focused CPU tests通过。真实TRAIN固定anchor0041、t=4.5s的非空Comm Task_1/RB0被执行前安全门拒绝：Domain仍绑定已failed的Task_1/Task_6，无本轮setter或env.step，第二场景未启动，无换动作/样本或科学失败重试。候选A可确定性准备合法当前动作但本轮真实执行未取得；候选B缺独立current behavior offer provider；C无动作终止及空域/缺字段/bridge/setter负路径通过。当前Flow支持与真实task执行条件不一致，Status=Awaiting Researcher Decision；不改Domain/Objective/Return。FINAL_FALLBACK_POLICY=RESEARCHER_DECISION_PENDING，FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，HYBRID_PLANNER=NOT_FROZEN；原Stage B=NOT_STARTED、DEFERRED / NOT_REQUIRED_FOR_CURRENT_MAINLINE；GPU=NOT_USED，locked_test=false。唯一下一动作是研究者审阅并决定一致性修复与复验范围；不自动开跑。

证据：`code/artifacts/protocols/pi_jwm_step6_4e_comm_fallback_v1_20261004/10_pre_formal_readiness_receipt.json`；`docs/implementation_records/STEP_06_4E_BUDGET_COMM_FALLBACK_CLOSURE.md`。以下为历史状态，较早预算待决定或机制PASS不覆盖本轮阻塞。

---

## 2026-10-04 STEP 6.4D 验收边界

既有静态64anchor×5seed→48原B512 SHA引用+272新B512→原320 B1024 SHA引用→320严格配对/首差/cluster统计→640raw inventory。无环境动作、无Future Target选样、无locked_test。 CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING；FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED；Stage B=NOT_STARTED；locked_test=false。 SEARCH_METHOD仍MH-CEM纯搜索骨架，非最终hybrid。

## 2026-10-03 STEP 6.4C 当前边界

运行前static Validation manifest→按stratum/SHA排序冻结16 anchors→96新B256/B512 GPU raw；配对引用48旧B1024 raw→六类/内部runtime统计→独立验收与D: ZIP。无新环境动作、无Future Target作为选择输入、无新TRAIN或locked_test读取。 CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING；FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，Stage B=NOT_STARTED，locked_test=false。

## 2026-10-03 STEP 6.4B 最小闭环真实反馈验收（当前）

STEP_6_4B=PASS，TWO_CYCLE_REAL_FEEDBACK_SMOKE=PASS，CLOSED_LOOP_MECHANISM_READINESS=PASS。固定TRAIN fixture、MH-CEM K4/rho0.1、CPU FP32 batch1、B64：仅执行首轮winner第一动作，仿真0.6→0.7秒，真实新观测重建state/graph/current posterior并完成第二次规划；下一轮root不是上一轮预测。两轮各64独特转移（合计128）；另保留一次动作执行前回执异常的64次尝试，实际总计192。live tensor/deadline、旧搜索不变性、防未来泄漏及参数/归一化不变全部PASS。SEARCH_METHOD=MH-CEM仍仅pure-search backbone；READY_FOR_BUDGET_CALIBRATION=true只是机制就绪，不是运行授权。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，FINAL_FALLBACK_POLICY=NOT_FROZEN，HYBRID_PLANNER=NOT_FROZEN；future Return-birth fixed-support limitation保持。Stage B=NOT_STARTED，GPU=NOT_USED，locked_test=false。唯一下一动作是研究者审阅并单独授权预算校准协议，不自动运行。

真实因果prefix→最近两帧History→冻结TRAIN normalization/slot mask→typed graph/state→current-observation posterior。零长度target/future_action仅表示无监督数据；不调用依赖future_steps的离线builder。fixture只读dev_train；未来审计字段白名单剥离，毒化/删除后posterior完全相同。locked_test_accessed=false。

记录：`docs/implementation_records/STEP_06_4B_MINIMAL_CLOSED_LOOP_TWO_CYCLE_SMOKE.md`；独立验收：`code/artifacts/protocols/pi_jwm_step6_4b_two_cycle_smoke_v1_20261003/13_final_acceptance.json`；合同：`docs/contracts/PIJWM_STEP_06_4B_LIVE_CLOSED_LOOP_SMOKE_V1.md`。以下为历史记录，其中“当前”仅表示记录时点。

---

## 2026-10-03 STEP 6.4A 闭环前就绪审计（当前）

STEP 6.4A审计完成（审计证据PASS），CLOSED_LOOP_READINESS=BLOCKED。SEARCH_METHOD=MH-CEM仍只为pure-search backbone，非最终hybrid。局部链路7 IMPLEMENTED/3 PARTIAL/5 MISSING；缺live history-only输入/belief/sidecar、winner动作序列/首动作及真实ID执行桥、研究者fallback和latency决定、两轮真实反馈MH证据。MH B1024搜索median90.506/P90 204.916/P95 284.152/max421.701秒；仿真slot0.1秒不是墙钟deadline，DECISION_LATENCY_REQUIREMENT=UNRESOLVED，尚无在线执行证据。Stage B用途由研究者冻结为online-budget trade-off，不能重选算法；A约30.46–41.85h、B NEW PROPOSAL约10.26–14.06h、C NEW PROPOSAL约1.54–2.11h，仅成本情景。4090_MIGRATION_NOT_YET_JUSTIFIED。Stage B=NOT_STARTED，GPU=NOT_USED，locked_test=false。唯一下一动作研究者确定fallback及decision latency模式，再授权最小接口集成；不自动运行实验。

禁止上一轮预测state/graph/latent写入下一真实root。新O_t+1必须fresh capture；_capture中的internal_metadata (future_task_schedule/future_dag_edges)审计字段须剥离，离线build_sample依赖future_steps不能直接在线用。

记录：`docs/implementation_records/STEP_06_4A_CLOSED_LOOP_READINESS_STAGE_B_PURPOSE_FREEZE.md`；机器审计：`code/artifacts/protocols/pi_jwm_step6_4a_readiness_v1_20261003/06_go_no_go_receipt.json`。下方为历史状态，不能用Stage A PASS替代闭环readiness。

---

## 2026-10-03 STEP 6.3D Stage A 最终验收（当前）

STEP_6_3D_VALIDATION_STAGE_A=PASS：960/960 原始结果完成并独立验身份、选法、配对统计及 SHA 归档；名义/实际一步转移均983,040。冻结规则选择 SEARCH_METHOD=MH-CEM，仅表示 Planner v1 structured-search backbone / pure-search baseline，不是最终 hybrid PI-JWM planner 冻结。三方法各160/320可评分H4（50%）；MH 对 S 为78胜/198平/44负，anchor-cluster 95% CI=[0.03125,0.184375]。正式运行40.6074小时、23.6410 cases/hour；GPU RTX3080Ti/CUDA/FP32/batch16 已硬停止。Stage B=NOT_STARTED，locked_test=false。future Return-birth 固定支持限制保留；无未解决执行阻塞。唯一下一动作是研究者审阅本次结果，禁止自动扩展实验。

证据链：960 raw → runner07/08 → CPU独立重建10/13 → 文件inventory12及ZIP/SHA14 → Context验收15/最终收口16。Stage A结束硬停止，无Stage B数据。

实施记录：`docs/implementation_records/STEP_06_3D_FORMAL_VALIDATION_STAGE_A.md`；独立验收：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/13_stage_a_acceptance_receipt.json`；归档 SHA：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/14_stage_a_archive_sha_manifest.json`。本机 D: 保留960 raw和ZIP，远端原始结果保留；Git仅保存小型证据。

---

以下均为历史记录；RUNNING / NOT_SELECTED 等较早状态不代表当前验收状态。

## 2026-10-01 Stage A 当前数据流

研究者已授权primary调用；RTX3080Ti冻结身份的B1024结果正原子写入solve_results/validation，完成文件经只读SFTP验身份/SHA备份至本地D:，启动前数量0，首批已产生真实结果。正式summary/方法选择待960完成；之后STOP，Stage B仍未启动。下方为启动前快照。

## 2026-10-01 STEP 6.3D BLOCKER CLOSURE

不可改的TRAIN raw/05/06/资格config/closure → SHA父级连接 → 新Validation config/current source/独立ID → 将来明确primary调用 → 1024主收据及方法选择 → STOP；将来另行授权diagnostic才读取Stage A并做256/512诊断。当前正式outcome数量仍0。 依据：`docs/contracts/PIJWM_STEP_06_3D_VALIDATION_STAGES_AND_CEM_UPDATE_SEMANTICS_V1.md`、`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_BLOCKER_CLOSURE.md`。

# 数据流与张量合同

## 2026-09-30 STEP 6.3D-PREFLIGHT-PATCH 锚点与诊断流

历史 01/02 锚点清单保留 → 原 split/规模四分位/Comp-base 分层中按 sample-id hash 替换 3/5 个静态零 cohort 锚点 → 新 15/16 正式清单（32/64）→ 8 个新 Raw 决策只读精确重放 → 19 合并 deadline sidecar → 20 静态资格验收。仅修正后的 32 TRAIN 进入 HRS seed6391/B_WM64 的 22 H4 支持诊断；Validation 不做搜索。21/23 是真实 TRAIN 的 CPU 批量等价/吞吐检查，24/25 是 manifest/接受收据。没有使用 future target 选样或改变 Raw。

## 2026-09-29 STEP 6.3D 进行中的搜索数据流

Formal TRAIN/Validation 静态候选域收据 → split 内分层哈希选取 32/64 非空锚点 → 原始轨迹只读重放得到精确对齐的当前 deadline sidecar → 冻结 checkpoint 的当前 latent/state/graph → 每步由预测状态重建 CandidateDomain 并按共享五层分布提出合法动作 → 一步 World Model 转移按 unique transition 计入 `B_WM` 且 cache hit 不重复计数 → 完整 H4 经既有 6.2B scorer 判定 `H_sup=4` 后才可参与 elite/比较。TRAIN 仅用于 CEM 配置选择；Validation 全矩阵和正式方法选择尚未完成。Future Target、`locked_test`、训练和闭环不进入此路径。

## 2026-09-29 STEP 6.3B/6.3C-PATCH 投影数据流

Formal TRAIN 原始 H1 action 保持不变 → 当前 causal state 的已有无线 Flow 唯一绑定出 `E_comm(t)` → 保留可绑定 Comm 行形成 Planner-v1 投影动作，逐行列出因同决策 Route 新建 Flow 而排除的历史行 → 在 TRAIN Comm 结构条件下检查选中 Task 数量、RB pair 和 251 个 joint 结构 → 记录 Comm 准入和 Comp/联合结构等残余。Formal Validation 只用于候选域描述；没有 Future Target、GPU、训练或 `locked_test`。

## 2026-09-29 STEP 6.3B Candidate data flow

Formal TRAIN action frames → frozen structural catalog; at each future step current/predicted state + catalog + structural choice → causal Task/relation/Exec/UAV binding → complete CandidateActionStep → multidimensional support label/admission. An admitted CandidateActionSequence can use the existing adapter/rollout/scorer; the grammar itself does not call them. `H_sup` remains pending until actual rollout. Validation is descriptive only and never alters the TRAIN catalog.

## STEP 6.2B-PATCH 当前 Route no-op 数据流

Planner v1 候选每 horizon 的 `route.entries=[]` → 6.0C gate PASS → 原 11 tensor adapter 将 Route Task/Flow indices 编译为负数哨兵 → 4.4 不执行 Route encoder 注入或 Route rule。任何非空 Route 在 gate 以 `OUTSIDE_PLANNER_ROUTE_NOOP_ONLY_V1` 拒绝，pending `flow_index=-1` 不再进入正式 rollout。Comm/Comp/Mob、scorer 五项和共用 `H_eff` 的数据流不变。下方 6.2B/6.2A-CLOSURE 段是历史路径。

## STEP 6.2B 历史评分数据流

当前因果 anchor/已对齐 deadline sidecar → Planner-only objective side-state；同一 anchor 的已给定合法候选 → Step 6.1 H1–H4 predicted trace；scorer 先对各候选求 `H_sup`、对集合求共用 `H_eff`，再计算五项 score/逐 Task/Horizon 分解。Future Target、future truth/FAILED label 不进入评分。Comm 分母取 anchor 当前有效无线关系条件下正式张量的全局 RB 维度，非旧 `rb_active_mask` 的关系行数。pending Flow Route 映射 `flow_index=-1` 时评分拒绝；需研究者处理当前 gate 与 fixed-support 合同冲突。

## STEP 6.2A-CLOSURE Planner Route domain

Planner v1 CandidateDomain emits only explicit Route no-op. Comm/Comp/Mob are rebuilt from the current causal or predicted state, then one admitted step is compiled by the existing adapter and passed to the unchanged frozen World Model transition. The domain uses TRAIN support only; no Future Target data is loaded. After each transition, state/graph/control fingerprints become the input to the next CandidateDomain.

## STEP 6.1 当前观测到 H4 反事实推演

Formal Validation 当前 Sample/Tensor/Graph + 同 frame/time 的 Raw 静态 CPU/UAV 控制侧状态 → 同一个 `PreparedRolloutAnchor`（当前 `Z_t^{PI,L_g}` 与 posterior mean）→ CONTROL/单一动作族改变 → 每步按预测 state 编译正式 11 action tensors → `one_step(prior_mode=mean, service_mode=expectation)` → 下一步预测 state/graph/latent，直到 H4。Future Target package 不进入此链；future posterior teacher/target encoder 未实例化。`stochastic_common_seed_diagnostic.json` 仅另行以显式 generator 做小范围配对复现。

## STEP 6.0C Planner-only 因果侧输入

当前 Raw `node_cpu_capacity_observation_rows` 的原始单位值和 observed mask → Planner 静态每时隙预算；Sample `static.agent_static_capability.value` 交叉核对，Tensor `agent_cpu_capacity_raw`/mask 与 Graph `agent_nodes.cpu_capacity`/mask 是对应静态表示。normalized CPU 不参与预算。当前 Raw `entities[]` 仅对 UAV 读取 `heading_unit=rad` 的 heading 和 elevation_rad → Planner-only 控制侧状态 → 六档绝对命令；下一步控制侧 heading/elevation 等于命令值，不预测 position/CSI/task/flow。Future Target、Model 输入、Formal Dataset 均不变。

## STEP 6.0B CPU/UAV 数据来源审计

CPU：`FogProfile.cpu` → Raw 决策容量行（带观察 mask）→ Sample `static.agent_static_capability` → Tensor `agent_cpu_capacity_raw`/mask → Graph `agent_nodes.cpu_capacity`；以上始终是静态容量。Comp action `allocated_cpu_per_s` → simulator callback → Task 实际服务；过去服务不是当前动态可用量。后者在当前输入链中 absent。UAV：Formal Dataset 行为策略写 `azimuth_rad/elevation_rad/speed_mps`，经 `TrafficScheduler.setUAVMobilityPatterns` 进入 AirFogSim；60 条已验哈希 Raw 的 11520 行动作范围只是数据支持，不是硬可行域。

## 2026-09-24 STEP 5.6A CUDA 消费路径（运行验收完成）

远端只使用可移植 Training Bundle：`formal_dataset_manifest.json → FormalTrainingInterface → FullFormalShardDataset → FullFormalTrainer(device="cuda")`。DataLoader 只读取 batch 所需的 Sample/Tensor/Graph/Target trajectory shard，五类 package 的原 hash 不变；不传 Raw。构造当前 wired capacity 所需的唯一双向链路已由本地 60/60 Raw 审计，作为 Formal v1 已冻结环境常量输入，不读取未来目标。

训练抽样按 seed+epoch 先打乱 48 条 train trajectory，再打乱各轨迹内部窗口；每 epoch 4416 个窗口各一次，validation 永不混入。未来 Return Route 后出现而当前无 Return Flow 槽位的 Comm 分量显式记为 fixed-support blocked；当前锚点已有的合法 typed Flow 在 prior 预测中提前完成时，Comm 仍可绑定该 current relation，但不复活 Flow。完整 1104-window GPU validation 已按 12 条 validation trajectory 分四个互斥组串行遍历，用各 family/horizon 的 numerator/count 聚合；唯一性、prior-only 和无参数更新总回执通过。

## 2026-09-23 Formal Dataset v1 当前链路

STEP 5.5-PATCH 增加正式消费分支：`packages/samples/index.json` 全量 5520 个窗口 → 以 frozen 48/12 trajectory split 校验 → 每次只读取 batch 所需的 trajectory shard → 按 sample identity 同步切取 Sample/Tensor/Graph/Target → `FullFormalTrainer`。encoder 的 base/extension/Flow stats 来自 Formal Dataset train-only normalization，Physical relation stats 从 48 条 train graph shard 流式计算；validation 不参与拟合。`runtime/` 1+1 只用于原 mini smoke，不能代表全量消费。

Future Return birth 从 target frame 的真实 typed Return Flow 与 current `input_entity_index.logical_flow` 比较；缺失 current slot 时只记录 target-side unsupported/fixed-support，当前 input 不变，Motion/CSI 有效 mask 保留。旧 package acceptance receipt 的三个零值仅是旧字段读取，须以 PATCH 全量结构审计为准；它按 5520 windows × 4 future frames 计数，Return-birth 事件 8828、unresolved 0、fixed-support blocked 8828。目标张量数值与原 frozen package 不变。

真实 AirFogSim Raw（60×96 transitions）→ H=2/L=4 model-ready Samples → trajectory-sharded Tensor / Typed Graph / Motion-CSI Target → 仅 48 条 train trajectory 拟合的 Normalization → manifest-relative 五类 package。固定 split 为 48 train/12 validation，对应 4416/1104 windows；Future Target 保持独立 namespace，Future Action unresolved=0，`locked_test` 不存在。五类 package 的 SHA-256、identity alignment、serialize/reload 和 deterministic rebuild 已通过机器验收。

原 STEP 5.5 CPU smoke 实际读取 `runtime/` 中 1 train + 1 validation，并非完整 5520-window package；其结论限于 `RUNTIME_MINI_SMOKE=PASS`。PATCH 另行验证正式 shard 消费路径；两种证据分开记录。

> 2026-09-18 Step 1 结论：下列 v5 数据流是旧协议下可追溯资产，尚未满足新 `00–06` 的 Agent/Communication/Task-Agent 关系和 Route/Comm/Comp/UAV 四类动作合同。稳定 ID/index、mask、split 和 train-only normalization 原则可复用；新 schema 尚未冻结。

## Step 2.2 real raw flow

One non-locked AirFogSim trajectory verified six repeated `Decision_t -> Route/Comm/Comp/UAV Mobility -> env.step() -> Outcome_t` transitions. Every next Decision is independently recollected at the next loop start. Route/Comm/Comp distinguish explicit empty/no-op from a missing field. Vehicle motion is advanced by SUMO; UAV mobility is the planner action. Evidence: `code/artifacts/protocols/pi_jwm_raw_multi_decision_step_real_airfogsim_v2_20260919/`.

## Step 2.4 frozen causal raw flow

The current Raw layer admits only tasks with `arrival_time_s <= decision_time_s` into `O_t`, History and the input-side Entity Index. Later AirFogSim schedules remain internal metadata. Decision rows include real CSI and masked CPU capacity observations; Outcome maps aggregate same-slot real transfer events and Task computed-size deltas. Raw simulator acceleration and canonical backward-difference acceleration are different fields; missing history produces `null + mask=false`. Evidence: `code/artifacts/protocols/pi_jwm_raw_contract_causal_complete_v2_20260919/`. Dataset/Tensor mapping is not started.

## 总流程

```text
AirFogSim 参考仿真运行
→ formal trajectory / bundle
→ tensorization 与非锁定 split
→ 因果运动字段派生
→ FormalAirFogSimWindowDataset
→ history + static + future_action + target
→ 双图底座与实体 RSSM
→ prior 20 步输出
→ FormalMetricAccumulator
→ checkpoint gate、manifest 与独立 acceptance
```

Source of truth：数据读取与访问守卫见 `code/src/pi_jwm/formal_airfogsim_dataset_v1.py`、`formal_airfogsim_window_v1.py`；当前 tensor 事实见其 manifest 和 validation report。

## 旧协议正式 tensor（Historical / Archived）

- 路径：`code/artifacts/formal_tensor/pi_jwm_v4_tensor_v5_causal_motion_h20_unlocked_20260906/`
- history/horizon：8/20。
- train/validation/calibration：9828/3276/1638 windows。
- 只包含 non-locked split；validation report 记录 `locked_test_not_materialized=true`、`locked_test_accessed=false`。
- normalization 来源固定为 train。
- 因果运动合同：`causal_backward_difference_v1`，由历史位置向后差分派生，不暴露未来运动。
- 构建入口：`code/scripts/build_formal_causal_motion_tensor_v1.py::build_causal_motion_tensor()`。

## Window 输出结构

`code/src/pi_jwm/formal_airfogsim_window_v1.py::FormalAirFogSimWindowDataset.__getitem__()` 返回：

- `history`：过去实体状态、presence/mask、DAG、聚合链路标签和六维 `node_motion_state/mask`。
- `static`：节点类型、端点索引、flow/task/DAG 有效性和跨图映射。
- `future_action`：`task_action`、presence、目标节点和显式源节点。
- `target`：未来 20 步状态、事件、DAG、链路活动/速率/RB 等评价标签。
- `metadata`：sample、split、合同等追溯信息。

## 核心对象含义

- node state 7维：位置、运动、计算能力与存储等；具体名称和单位来自 `code/src/pi_jwm/airfogsim_tensor_v2.py` 与 metric registry。
- physical edge state 5维：distance、csi_mean、rate_sum、active_task_count、allocated_rb_count。
- flow state 5维：total_data、remaining_data、delivered_cumulative、delivered_this_slot、age。
- task state 8维：数据量、工作量、时间和任务进度相关字段。
- 信息 agent 当前没有独立观测张量，使用所附着物理节点的编码表示。

## 训练数据流

DataLoader → 模型 prior/teacher 输出 → `formal_world_model_loss()`。base 阶段训练确定性底座；RSSM 阶段冻结 base 并训练实体级随机动力学。类别权重由 train 数据计算，validation/calibration 不反向进入训练统计。

## 评价数据流

`code/src/pi_jwm/formal_world_model_metrics_v1.py::FormalMetricAccumulator` 按 horizon、mask、单位和分母累计连续状态、二分类事件、不确定性和系统指标。`code/src/pi_jwm/formal_p4_gate_v1.py::evaluate_p4_checkpoint_gates()` 将当前 checkpoint 与冻结基线比较。正式数字最终必须以 acceptance JSON 重算结果为准。

## 安全边界

- `require_split_access()` 默认拒绝 locked split；正式 runner 还拒绝路径中出现 `locked_test`。
- `locked_test_accessed=false`。
- `formal_performance_claim_ready=false`。
- 通信 Outcome 拆为 `wireless_delivered_data_by_task`、`wired_delivered_data_by_task` 和两部分按 task 聚合的 `delivered_data_by_task`。wired source 是真实 `WiredNetworkManager.step` 返回的 slot transmitted bytes；`{}` + observed mask 表示已观测但无服务，`null` + missing mask/reason 表示不可恢复。
- Raw Trajectory Layer / 01 与当前最小 Dataset/Tensor / 02 已冻结；STEP 4.2A 以独立版本链生成 graph input extension，但尚未生成 graph object。
- Step 3.1F 最小样本：History 为 `[t-H+1,t]` 的 `H=2` observation，并在过去 `tau<t` 行保留对齐的已执行四类 Action 和 Outcome；当前帧不含 `A_t/Y_t`。Future Action/Target 为 `[t,t+L-1]` 的 `L=2` 帧。input physical/task index 来自整个 History 的因果可观对象 union，flow index 来自过去 Outcome transfer event；Future Action 先按 anchor visibility 拒绝不可见 object，再引用同一 static union index；future-only endpoint 仍不进入 input Static。
- STEP 3.3F CPU collation 入口为 `code/src/pi_jwm/step3_3_model_input_tensor_v1.py`；12 个 Step 3.2 sample 生成 fixed-shape arrays。Past Outcome 为独立 H-1 轴；Target 保留 future entity/task/flow/service；stable index、固定 vocab、padding/mask 和 target namespace 均有 semantic receipt。该 tensor 尚未被双图或模型读取。
- STEP 4.1 mapping 已核实：position、heading/elevation、wireless CSI、CPU static capacity 和若干 Task current fields 在 Raw 有来源但未进入当前 input tensor；wired relation 可由 `environment.wired_edges` / `hasLink` 取得但尚未逐 Decision 物化，无 CSI 时以 type + feature mask 表示；可选 wired numeric state 不属于 03 minimum。完整 stateful Flow 在当前 Raw 不足。过去 `past_outcome_flow_service` 仍只是一条 hop service outcome，不能改名成 current Flow total/rem。
- STEP 4.2A 当前链路：原 Raw + decision-before-action wired amendment → Sample v5（position、typed Comm、static CPU、Task current、Src/Host/Exec/Ret）→ trajectory split/train-only normalization → Tensor v3。旧 Step 3 arrays 保留；Future Target 只用于隔离校验，不进入 History input。STEP 4.2B source audit 进一步确认 stable stateful Flow、Physical topology 和 graph object 仍不存在。
- STEP 4.2B 机器证据：`transmitted_size` 是当前 stage/hop progress，完成 hop 后 reset；Input/Return remaining 与 stable identity 未证明，DAG 不生成 DepData Flow。综合 verdict=`FLOW_CONTRACT_NOT_YET_SUPPORTED`。
- STEP 4.2B-PATCH：Flow verdict 仅由 Flow-specific evidence 计算；dynamic available CPU、storage、wired queue/load/utilization 是独立 `other_information_graph_gaps`。simulator-issued Flow ID unavailable 是事实，logical `task_id + input/return` identity 是否采用留待研究者决定；DepData 无真实 transfer process 也不允许由 DAG 虚构。
- STEP 4.2C-C（含 PATCH）：`code/src/pi_jwm/step4_2c_c_flow_sample_tensor_v1.py` 消费 C-B Raw 的 `logical_flow_rows/carrying_rows`，建立独立 History `logical_flow` union 与 target namespace。Logical Flow 保存 FlowID/Epoch/destination/total/E2E/presence/status；Carrying 保存 holder/hop/route/progress；completed/superseded known row 与 padding 分开。仅 `total_data/e2e_delivered/e2e_remaining/hop_progress/hop_remaining` 在 `known=true AND presence=true AND feature_mask=true AND value!=null AND split=dev_train` 上标准化，stats 的 `mask_policy` 精确保留该 Step 3.2 policy，单位为 AirFogSim data-unit；categorical/reference/Epoch/RouteRevision/presence 不标准化。History/target Logical/Carrying 四组 tensor semantic equality 与 target carrying future ground-truth namespace 均有机器检查。Tensor artifact 是 CPU/non-locked development evidence，不是 formal Dataset。
- STEP 4.3A：`step4_3a_typed_dual_graph_builder_v1.py` 只读取冻结 Tensor 的 `history[-1]`。位置/运动经显式 development topology config 形成 Physical blocks；其余 current tensor namespaces 分别进入独立 Information blocks；Align 使用同一 entity index，GeoComm 使用 wireless Comm endpoints 的有效 Physical representation。target namespace counterfactual 不改变当前图。
- STEP 4.3B：`step4_3b_dual_graph_encoder_v1.py` 读取完整 History 的 Physical/Agent/Task/Logical Flow/Carrying raw fields 与 fixed train-only stats，再结合 STEP 4.3A current relation/connectivity，输出 aligned `Z_t^{PI,L_g}`。Future Target/Future Action 不进入 read path；graph layers 只做同一时刻表示细化，不执行状态转移。
- STEP 4.4：`step4_4_structured_rssm_world_model_v1.py` 将 `Z_t^{PI,L_g}` 初始化为五类 aligned h 与 Vehicle/Comm z，按 stable slot 路由 Route/Comm/Comp/Mobility；每步执行 dynamics graph interaction → prior unknown dynamics → known stochastic wireless outage → deterministic Physical/Comm/Flow/CPU/Task rules → predicted graph rebuild → state feedback。已有 Return Flow 由 current-support `task_index + flow_type_index=Return` 精确绑定；冻结 current-side 不含 `Task.return_size`，因此无 slot 时 requirement 保持 unknown，并阻止错误 final completion。Future Target 不创建 slot或改变 binding。DAG 只看有效前驱；terminal Flow 同步 remaining/presence/carrying/status。当前仅有未训练 CPU rollout evidence。
- STEP 5.1A-PATCH：`code/src/pi_jwm/step5_1a_motion_csi_target_contract_v1.py` 从 STEP 4.2A Sample 与真实 raw `outcome.channel_rows[].channel_attenuation_db` 构造 additive Future Target。Vehicle Motion 为 local one-step `[p_(t+k)-p_(t+k-1), v_(t+k)]`；第一步参考 History current，后续参考上一 Future GT frame。delta 使用冻结 position std（不减 position mean），speed/CSI 使用冻结 train-only mean/std。Motion entity 轴固定采用 current `input_entity_index["physical"]`；CSI relation 轴固定采用 current model communication slot，并按 relation identity、endpoint input slots、relation type 与 RB identity 对齐。12 个 non-locked development samples 的 patched receipt `passed=true`；5.1D 只在 target encoder/posterior/loss 路径读取 target，encoder/current prior 不读取；这不是正式 Dataset。
- STEP 5.1A 保持 target 与 History/Input namespace 隔离；unsupported/unresolved/fixed-support-blocked 只进入 side metadata，不删除 window，也不改 Motion/CSI masks。5.1D 已在 CPU development path 实际执行 posterior/loss/metric；Future Target 仍只进入 posterior，不进入 prior。
- STEP 5.2-PATCH：`step5_2_training_loop_v1.py` 使用同一 12-sample unified lineage（`dev_train=8`、`dev_validation=4`）。Stage 1 将 Motion/CSI target 分别编码到对应 future posterior，并用 posterior mean 做训练期预测与 KL；Stage 2 和 validation 先用 current-observation posterior `q(z_t|h_t,Z_t)` 初始化，之后只用 prior 和上一步预测状态递归 rollout。Future Target 只用于 Motion/CSI loss 与 training-only KL teacher；validation 使用 `model.eval()+no_grad()`，runtime proof 记录 future posterior teacher 与 target encoder 调用均为 0。验证损失按每个 horizon 的 Motion/CSI numerator/count 全验证集聚合。该路径仅完成少量 CPU optimizer smoke、prior-only validation 与 identity-safe checkpoint/resume。
- STEP 4.2A-PATCH mask rule：observer 的 supported wireless directed relation 与 CSI feature observability 是两个层次。endpoint present 且 structural row 存在时，CSI `observed_mask=false` 仍保留 relation validity；CSI tensor mask=false、placeholder=0。relation presence=false 时 CSI mask 不得为 true。wired valid/no-CSI 使用同一分层原则。
- STEP 4.2C-B Raw Flow rule：`target_node_id` 是 current action/carrying-hop target，不是可靠的 end-to-end destination。Input logical destination 从已建立 offload route terminal 捕获；Return 从 Decision task `return_destination_id` 捕获。Flow row 保存 source/capture phase；同一 `(TaskID, FlowType, Epoch)` destination 固定。真实两跳只在最终 hop 增加 E2E delivered，普通 hop advancement 只推进 hop index。
- Remaining Task source：`_extract_tasks()` 已读取 return size/deadline/priority，但 frozen Raw decision row 未透传；它们不是 simulator-source missing。`task_delay` 已由当前 `elapsed_time_s=max(decision_time-arrival_time,0)` 因果表达。

## 2026-09-22 STEP 5.1C-PATCH

Unified Flow samples now use the same 12-window lineage as the 5.1A target. Physical and Communication support identity is checked slot by slot, with endpoint indices reverse-mapped to real entity IDs. Normalization is fit from unified `dev_train` History only (8 samples); validation (4 samples) is apply-only and Future Target is excluded. Historical 5-sample Flow stats remain provenance-only.

Unverified：未在当前 tensor manifest、loader 或模型实际读路径出现的字段，不得推断为当前模型输入。

## 2026-09-19 Raw 状态

单步、多步、因果字段与 return route 已完成真实验收。Raw 层冻结不等于 Dataset/Tensor 已实现。
# STEP 5.1D unified paired path（2026-09-22）

12 个 unified samples 使用完整 Flow Tensor package，保留 contract、sample IDs/static/metadata、base Step 3.3 checks、unified dev_train-only Flow stats 和 ndarray。每个 sample 独立重建 4.3A graph（10/74 capacity）与 4.3B encoder，再由自身 state、真实 Future Action 和 target 进入两步 recursive STEP 4.4 prior/posterior/decoder。5.1D-PATCH receipt 47/47，pairing 12/12，unified stats source IDs、4.2A frozen batch recovery、exact upstream train lineage 与 runtime prior-target isolation 通过。Route/Comp 真实 non-empty coverage 为 0，仅验证 explicit no-op。
# 2026-09-28 STEP 6.2A Planner objective provenance

The source-to-metric matrix is `code/artifacts/protocols/pi_jwm_step6_2a_planner_objective_semantics_audit_v1_20260928/10_objective_field_provenance_matrix.json`. It separates simulator runtime, observer, Formal Raw, Sample, Tensor, Graph, World Model, and Planner-side availability. Deadline/arrival/priority/return support may exist upstream but are not all exposed in the frozen causal Planner state; they must not be reconstructed from Future Target, failure labels, or future schedules.
# 2026-09-28 Planner-only sidecar

Formal Raw 原样保留；当前 Raw 已含 `arrival_time_s`、`required_returned_size`、`return_destination_id`。非锁定 validation anchor 通过同种子/配置/已执行动作前缀重放，决策前新增 deadline sidecar，精确对齐 6 个 Task ID/槽位及当前物理状态。sidecar 不进入 Formal Sample/Tensor、训练 normalization 或 checkpoint。实际 Return requirement 还需预测计算节点与 Return 目的地不同；仅正返回大小不足以确定。
2026-09-30：3080 Ti 上正式 Dataset 保留原路径；266 个 4090 源文件与 60 条 Raw 逐项 SHA 一致，冻结 best.pt SHA 为 `941ee94131d406de914a79aeda43e929c92727631263d85221615422146a32c9`。缺少的 58 条 Raw 经研究者批准由本地 SHA 一致副本补齐。推演在 CUDA FP32，搜索缓存/前缀在主机内存；正式调参与 Validation 搜索未启动。

## 2026-10-11 R1 Route→Flow runtime boundary

真实执行顺序已由 AirFogSim runtime trace 记录：Route setter 写入 buffer → `_updateTask` 消费并转为 returning → `checkTasks` TTI 检查 → `_updateWirelessCommunication` 分配/执行 RB。Task_5 在第三步即失败，故当前 root 没有新的 Return transfer。模型侧同一 root 的 U2U relation 38 存在；Shadow Flow birth 只在隔离诊断中提前加入 state，不能视为正式动作执行后的真实配对。
## 2026-10-11 — 6.4M 动态状态合同补充

当前可复核的事件顺序和数据边界见 `docs/contracts/PIJWM_STEP_06_4M_ROUTE_COMM_FLOW_DYNAMIC_STATE_CONTRACT_V1.md`。R1 真实 trace 证明“通信关系存在”“Flow 已 birth”“当前 tick 获得服务”不能合并：Task_5 的 Route 被消费并进入 returning 后，旧 transmission TTI 先失败，未进行 RB/service。隔离参考 `code/src/pi_jwm/step6_4m_route_comm_flow_contract_v1.py` 只验证 ID→slot/index、single-hop Route、Comm qualification、TTI-before-service 和 E2E conservation，不修改 Tensor/Graph/latent。

新增 Flow 对现有模型 anchor 需要 append slot 32，使用 relation 38（UAV_0→UAV_1）；这只是只读 binding 观察，不能作为正式 World Model dynamic birth 已实现的证据。Future Return birth、cold-start hidden、anchor-frozen burden mask 和正式 Scorer comparability 仍是未解决边界。
