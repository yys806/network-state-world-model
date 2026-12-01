<!-- PIJWM R2-09A 2026-10-27 -->
## 2026-10-27 — R2-09A 生命周期模块

新增 `deterministic_cpu_service_lifecycle_v1.py`。它复用 `scenario_contract_v1.record/validate_record/validate_scene_config`，不调用 AirFogSim；`DeterministicLifecyclePolicy` 显式承载速率单位、RB 数量、RSU 处理时长、截止边界和同刻策略，`DeterministicCpuServiceLifecycle` 维护请求/包 transfer、RB 区间、ServiceResult、PerceptionResult 和事件回执。
<!-- END PIJWM R2-09A -->

<!-- PIJWM R2-08 2026-10-27 -->
## 2026-10-27 — R2-08 可复用接口入口

code/src/pi_jwm/scenario_contract_v1.py提供validate_scene_config/validate_record/validate_record_graph、区域独立抽样、动作推进检查、R2-05B/R2-07转换。配置在code/scripts/configs/pi_jwm_scenario_v1.*及interfaces_v1.schema.json；25项专项测试在test_scenario_contract_v1.py。

合同：docs/contracts/PIJWM_SCENARIO_CONTRACT_V1.md；报告：docs/implementation_records/STEP_R2_08_SCENARIO_CONTRACT_INTERFACES.md；最终验收：code/artifacts/audit/pi_jwm_r2_08_scenario_contract_20261027/final_acceptance_v2/result.json。无数据集访问、GPU、训练或locked_test；只完成任务3合同，不自动开始任务4。
<!-- END PIJWM R2-08 -->

<!-- V2U4REAL R2-07 2026-10-27 -->
## 2026-10-27 — R2-07自有接口入口

v2u4real_interface_v1.make_absolute_replay_manager新增显式dynamic_vehicle_ids选项，默认合同不变；airfogsim_service_interface_v1新增observe_post_step、slot_service、read_post_step_link_service。专项入口code/scripts/audit_airfogsim_trajectory_clock_radio_r2_07.py和code/tests/test_airfogsim_service_interface_r2_07.py；不改第三方传播实现。

记录：docs/implementation_records/STEP_R2_07_AIRFOGSIM_TRAJECTORY_CLOCK_RADIO_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_airfogsim_r2_07_20261027/result.json。只用合成CPU输入，无数据集读取、GPU、训练、非train访问、下载或vendor修改；任务3/4本轮NOT_RUN，不自动启动。
<!-- END V2U4REAL R2-07 -->

<!-- V2U4REAL R2-06 2026-10-27 -->
## 2026-10-27 — R2-06 离线增量审计入口

code/scripts/audit_v2u4real_r2_06_modality_v1.py重核训练包/原始文件SHA，复用完整包目录、旧相机/几何/标签/软件链证据；不解码PCD、不运行检测器。code/tests/test_v2u4real_r2_06_modality_v1.py包含17项专项合同测试。

实施记录：docs/implementation_records/STEP_R2_06_V2U4REAL_RGB_LIDAR_MODALITY_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_r2_06_20261027/result.json。仅train/CPU审计；GPU、训练、模型推理、validation/test/locked_test和新下载均未执行。
<!-- END V2U4REAL R2-06 -->

<!-- V2U4REAL R2-05B 2026-10-27 -->
## 2026-10-27 — 感知接口与 AirFogSim 应用适配层

`code/src/pi_jwm/v2u4real_perception_interface_v1.py` 提供严格 `PerceptionFrame`/`DetectionResult` 合同、固定真实帧读取和只用 XYZ 的 `MockPerception`；`code/src/pi_jwm/v2u4real_airfogsim_adapter_v1.py` 将 canonical payload 注册为 AirFogSim `TaskManager` waiting-to-offload 记录。入口 `code/scripts/run_v2u4real_r2_05b_interface_v1.py` 复用 R1 回放辅助和 R2-04C 只读标签回执，落盘数据/标签/感知/应用/无线分层状态。该模块不改变世界模型、规划器、第三方 AirFogSim 源码或通信协议。

实际 conda CPU 证据：`code/artifacts/audit/v2u4real_r2_05b_20261027/airfogsim_cpu_smoke_20261027/acceptance.json`；基础环境缺 `traci` 的阻塞证据在父目录 `acceptance.json`。
<!-- END V2U4REAL R2-05B -->

<!-- V2U4REAL R2-05A 2026-10-27 -->
## 2026-10-27 — STEP R2-05A 感知基线审计（草案待审）

新增code/scripts/audit_v2u4real_r2_05a_baseline_data_eval_v1.py及专项测试；复用严格读取/来源工具和官方原函数体。只运行字段/评价探针，不连接PI-JWM核心或检测服务。

实施记录：docs/implementation_records/STEP_R2_05A_V2U4REAL_BASELINE_DATA_EVAL_AUDIT.md；草案：docs/contracts/PIJWM_PERCEPTION_BASELINE_DATA_EVAL_CONTRACT_DRAFT_V1.md；机器证据：code/artifacts/audit/v2u4real_r2_05a_20261027/result.json。未用GPU/locked_test/训练/推理服务；无正式标签写回。
<!-- END V2U4REAL R2-05A -->

<!-- V2U4REAL R2-04C 2026-10-27 -->
## 2026-10-27 — STEP R2-04C 官方标签合并规则冻结

方案B已由研究者明确选择并冻结：同ID冲突时UAV覆盖车辆，车辆独有和UAV独有对象保留。该规则是implementation-faithful policy，不声称与论文所有文字一致。五帧内存模拟通过，原始YAML未写回；不启动R2-05、GPU或locked_test。

新增 `code/scripts/audit_v2u4real_r2_04c_label_merge_policy_v1.py` 和正式合同 `docs/contracts/PIJWM_V2U4REAL_LABEL_MERGE_POLICY_V1.md`；只读模拟，不改核心模块。

详见 [R2-04C实施记录](../docs/implementation_records/STEP_R2_04C_V2U4REAL_LABEL_MERGE_POLICY.md) 和正式合同 `docs/contracts/PIJWM_V2U4REAL_LABEL_MERGE_POLICY_V1.md`；机器结果 `code/artifacts/audit/v2u4real_r2_04c_20261027/result.json`。
<!-- END V2U4REAL R2-04C -->

<!-- V2U4REAL R2-04B 2026-10-26 -->
## 2026-10-26 — STEP R2-04B 五帧内部几何审计完成

R2-04B 固定五帧20文件身份/读取及官方变换数学检查5/5通过；8次同ID中心距离0.129–1.113代码单位，尺寸跨端存在稳定差异，仅支持有限内部一致性。真实物理对齐NOT_ESTABLISHED；无GPU/locked_test/回放/训练/ICP。

新增入口 `code/scripts/audit_v2u4real_r2_04b_multiframe_coordinate_consistency_v1.py`，原样复用R2-04A及严格读取器，未修改它们。

详见 [R2-04B 实施记录](../docs/implementation_records/STEP_R2_04B_V2U4REAL_MULTI_FRAME_COORDINATE_CONSISTENCY.md)；实测以 `code/artifacts/audit/v2u4real_r2_04b_20261026/result.json` 为准。坐标合同已分层记录，但轴向/标定/物理时钟未独立核验；不自动开放R2-05。
<!-- END V2U4REAL R2-04B -->

<!-- V2U4REAL R2-04A 2026-10-26 -->
## 2026-10-26 — STEP R2-04A 单帧数学诊断完成，物理对齐未建立

固定 train 单帧 1752814590.2 的官方 list/list 相对变换及全点正逆/距离检查 PASS；标注仅 official_code_interpretation_only，真实物理对齐 NOT_ESTABLISHED。无 GPU、locked_test、回放或训练。

入口 `code/scripts/audit_v2u4real_r2_04a_single_frame_geometry_v1.py`；复用 v2u4real_interface_v1 读取与刚体工具，不改核心模块。

详见 [R2-04A 实施记录](../docs/implementation_records/STEP_R2_04A_V2U4REAL_SINGLE_FRAME_GEOMETRY.md)；原始证据 `code/artifacts/audit/v2u4real_r2_04a_20261026/result.json`。先前 R2-03 的“未执行真实变换”仅描述其历史时点；本轮新授权只完成有限诊断，没有解除 R2-04 物理验收阻塞。
<!-- END V2U4REAL R2-04A -->

<!-- V2U4REAL R2-03 2026-10-26 -->
## 2026-10-26 — V2U4Real 只读数据合同审计

新增 `code/scripts/audit_v2u4real_r2_03_v1.py`，复用 `pi_jwm.v2u4real_interface_v1` 的 PCD/YAML 读取器，针对固定 16 键清单生成字段、文件哈希、解码点云哈希与读取状态回执；脚本不做坐标变换。证据与限制见 [R2-03 实施记录](../docs/implementation_records/STEP_R2_03_V2U4REAL_DATA_CONTRACT_AUDIT.md)。
<!-- END V2U4REAL R2-03 -->

<!-- V2U4REAL R2-02 2026-10-26 -->
## 2026-10-26 — V2U4Real 完整真实样本准备（总体 BLOCKED）

新增独立准备入口 `code/scripts/prepare_v2u4real_r2_02_v1.py`（download/inventory/extract/audit）；复用 R2-01 固定配置和 R1 PCD/YAML 读取器，不改模型或仿真器。证据在 `code/artifacts/manifests/v2u4real_r2_02_20261026/`。

详见 [R2-02 实施记录](../docs/implementation_records/STEP_R2_02_V2U4REAL_COMPLETE_SAMPLES.md)；结论以实际文件和机器审计为准。
<!-- END V2U4REAL R2-02 -->

<!-- V2U4REAL R2-01 2026-10-26 -->
## 2026-10-26 — 真实训练数据与官方资料准备

R2-01 入口 code/scripts/prepare_v2u4real_r2_01_v1.py，配置 code/scripts/configs/v2u4real_r2_01.json；只复用 v2u4real_interface_v1.read_pcd_xyz/audit_dataset，未改 R1 模块。真实原始文件在被忽略的 code/artifacts/data/v2u4real_r2_01/；资料与交付清单在 code/artifacts/manifests/v2u4real_r2_01_20261026/。

详见 [R2-01 实施记录](../docs/implementation_records/STEP_R2_01_V2U4REAL_DATA_PREPARATION.md)；本条仅作导航，以原始文件、来源和审计为准。
<!-- END V2U4REAL R2-01 -->

<!-- V2U4REAL R1 2026-10-25 -->
## 2026-10-25 — 车—UAV 数据/仿真接口第一轮审计

接口工具 code/src/pi_jwm/v2u4real_interface_v1.py；入口 code/scripts/run_v2u4real_airfogsim_interface_v1.py；官方变换检查 probe_v2u4real_official_transform_v1.py；测试 test_v2u4real_interface_v1.py；源码锁定 code/reference/V2U4Real.SOURCE.json。均独立于旧研究模型。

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

新增code/src/pi_jwm/step6_4i_{episode,episode_runner,real_metrics}_v1.py；code/scripts/step6_4i_live_planner_v1.py；run_step6_4i_cpu_smoke_v1.py、run_step6_4i_fallback_smoke_v1.py、audit_step6_4i_cpu_preparation_v1.py；test_step6_4i*.py。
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

新增Task predicate模块、全量pre/post静态audit、assess未来域证书/旧rawSHA、真实Comm runner和6F tests。仅grammar/live bridge接入predicate；CEM、Objective、WM、Dataset保持。候选A复用6E fallback dispatch，不新增setter。

证据：`docs/implementation_records/STEP_06_4F_COMM_ELIGIBILITY_RECONCILIATION.md`；`code/artifacts/protocols/pi_jwm_step6_4f_comm_eligibility_v1_20261004/09_final_acceptance_receipt.json`；`code/artifacts/protocols/pi_jwm_step6_4f_comm_eligibility_v1_20261004/07_formal_search_evidence_reuse_assessment.json`。历史6.4E BLOCKED及旧搜索accepted状态仅在旧定义内保留。

以下为历史状态，旧PASS不代表新资格定义下已经重新验证。

---

## 2026-10-04 STEP 6.4E 预算决定与真实执行阻塞（当前）

STEP_6_4E=BLOCKED，CLOSED_LOOP_PRE_FORMAL_READINESS=BLOCKED。研究者正式冻结 PLANNER_V1_CLOSED_LOOP_B_WM=512，仅 MH-CEM K4/rho0.1 pure-search；B1024保留高预算参考，不声称等价/最优，6.4D后两项目标质量损失仍记录。统一fallback接口CPU合同就绪，33 focused CPU tests通过。真实TRAIN固定anchor0041、t=4.5s的非空Comm Task_1/RB0被执行前安全门拒绝：Domain仍绑定已failed的Task_1/Task_6，无本轮setter或env.step，第二场景未启动，无换动作/样本或科学失败重试。候选A可确定性准备合法当前动作但本轮真实执行未取得；候选B缺独立current behavior offer provider；C无动作终止及空域/缺字段/bridge/setter负路径通过。当前Flow支持与真实task执行条件不一致，Status=Awaiting Researcher Decision；不改Domain/Objective/Return。FINAL_FALLBACK_POLICY=RESEARCHER_DECISION_PENDING，FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，HYBRID_PLANNER=NOT_FROZEN；原Stage B=NOT_STARTED、DEFERRED / NOT_REQUIRED_FOR_CURRENT_MAINLINE；GPU=NOT_USED，locked_test=false。唯一下一动作是研究者审阅并决定一致性修复与复验范围；不自动开跑。

证据：`code/artifacts/protocols/pi_jwm_step6_4e_comm_fallback_v1_20261004/10_pre_formal_readiness_receipt.json`；`docs/implementation_records/STEP_06_4E_BUDGET_COMM_FALLBACK_CLOSURE.md`。以下为历史状态，较早预算待决定或机制PASS不覆盖本轮阻塞。

---

## 2026-10-04 STEP 6.4D 验收边界

6.4D入口prepare_step6_4d_full_cohort_b512_v1.py、run_step6_4d_full_cohort_b512_v1.py；独立auditor为audit_step6_4d_completed_expansion_v1.py，机器验收17/18/19。 CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING；FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED；Stage B=NOT_STARTED；locked_test=false。 SEARCH_METHOD仍MH-CEM纯搜索骨架，非最终hybrid。

## 2026-10-03 STEP 6.4C 当前边界

预算校准模块：code/src/pi_jwm/step6_4c_budget_calibration_v1.py；prepare/run/manage_step6_4c scripts；analysis-only audit_step6_4c_completed_budget_calibration_v1.py。独立namespace pi_jwm_step6_4c_mh_budget_calibration_v1_20261003；运行身份07b，07为未执行前置身份（0 GPU cases）并保留；新增auditor不属于GPU执行source closure。 CLOSED_LOOP_BUDGET=RESEARCHER_DECISION_PENDING；FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，Stage B=NOT_STARTED，locked_test=false。

## 2026-10-03 STEP 6.4B 最小闭环真实反馈验收（当前）

STEP_6_4B=PASS，TWO_CYCLE_REAL_FEEDBACK_SMOKE=PASS，CLOSED_LOOP_MECHANISM_READINESS=PASS。固定TRAIN fixture、MH-CEM K4/rho0.1、CPU FP32 batch1、B64：仅执行首轮winner第一动作，仿真0.6→0.7秒，真实新观测重建state/graph/current posterior并完成第二次规划；下一轮root不是上一轮预测。两轮各64独特转移（合计128）；另保留一次动作执行前回执异常的64次尝试，实际总计192。live tensor/deadline、旧搜索不变性、防未来泄漏及参数/归一化不变全部PASS。SEARCH_METHOD=MH-CEM仍仅pure-search backbone；READY_FOR_BUDGET_CALIBRATION=true只是机制就绪，不是运行授权。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED，FINAL_FALLBACK_POLICY=NOT_FROZEN，HYBRID_PLANNER=NOT_FROZEN；future Return-birth fixed-support limitation保持。Stage B=NOT_STARTED，GPU=NOT_USED，locked_test=false。唯一下一动作是研究者审阅并单独授权预算校准协议，不自动运行。

SearchOutcome新增winner_sequence/winner_first_action，旧数学、RNG、排序、cache和预算不变；formal result JSON仍剔除此新增对象，旧Stage A身份对新源码继续拒绝。collector新增决策前hook，默认历史行为不变。

记录：`docs/implementation_records/STEP_06_4B_MINIMAL_CLOSED_LOOP_TWO_CYCLE_SMOKE.md`；独立验收：`code/artifacts/protocols/pi_jwm_step6_4b_two_cycle_smoke_v1_20261003/13_final_acceptance.json`；合同：`docs/contracts/PIJWM_STEP_06_4B_LIVE_CLOSED_LOOP_SMOKE_V1.md`。以下为历史记录，其中“当前”仅表示记录时点。

---

## 2026-10-03 STEP 6.4A 闭环前就绪审计（当前）

STEP 6.4A审计完成（审计证据PASS），CLOSED_LOOP_READINESS=BLOCKED。SEARCH_METHOD=MH-CEM仍只为pure-search backbone，非最终hybrid。局部链路7 IMPLEMENTED/3 PARTIAL/5 MISSING；缺live history-only输入/belief/sidecar、winner动作序列/首动作及真实ID执行桥、研究者fallback和latency决定、两轮真实反馈MH证据。MH B1024搜索median90.506/P90 204.916/P95 284.152/max421.701秒；仿真slot0.1秒不是墙钟deadline，DECISION_LATENCY_REQUIREMENT=UNRESOLVED，尚无在线执行证据。Stage B用途由研究者冻结为online-budget trade-off，不能重选算法；A约30.46–41.85h、B NEW PROPOSAL约10.26–14.06h、C NEW PROPOSAL约1.54–2.11h，仅成本情景。4090_MIGRATION_NOT_YET_JUSTIFIED。Stage B=NOT_STARTED，GPU=NOT_USED，locked_test=false。唯一下一动作研究者确定fallback及decision latency模式，再授权最小接口集成；不自动运行实验。

新增静态/CPU脚本audit_step6_4a_closed_loop_readiness_v1.py和两项测试；冻结科研source16不变。具体每段函数/行号/SHA在01收据。

记录：`docs/implementation_records/STEP_06_4A_CLOSED_LOOP_READINESS_STAGE_B_PURPOSE_FREEZE.md`；机器审计：`code/artifacts/protocols/pi_jwm_step6_4a_readiness_v1_20261003/06_go_no_go_receipt.json`。下方为历史状态，不能用Stage A PASS替代闭环readiness。

---

## 2026-10-03 STEP 6.3D Stage A 最终验收（当前）

STEP_6_3D_VALIDATION_STAGE_A=PASS：960/960 原始结果完成并独立验身份、选法、配对统计及 SHA 归档；名义/实际一步转移均983,040。冻结规则选择 SEARCH_METHOD=MH-CEM，仅表示 Planner v1 structured-search backbone / pure-search baseline，不是最终 hybrid PI-JWM planner 冻结。三方法各160/320可评分H4（50%）；MH 对 S 为78胜/198平/44负，anchor-cluster 95% CI=[0.03125,0.184375]。正式运行40.6074小时、23.6410 cases/hour；GPU RTX3080Ti/CUDA/FP32/batch16 已硬停止。Stage B=NOT_STARTED，locked_test=false。future Return-birth 固定支持限制保留；无未解决执行阻塞。唯一下一动作是研究者审阅本次结果，禁止自动扩展实验。

新增 `code/scripts/close_step6_3d_validation_stage_a_v1.py` 只读取完成结果做CPU验收，不执行搜索；knowledge-index新增Stage A结果的28数值与验收证据逐项核对。两项新测试覆盖身份/统计/时钟/索引拒绝门。冻结科研模块不变。

实施记录：`docs/implementation_records/STEP_06_3D_FORMAL_VALIDATION_STAGE_A.md`；独立验收：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/13_stage_a_acceptance_receipt.json`；归档 SHA：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/14_stage_a_archive_sha_manifest.json`。本机 D: 保留960 raw和ZIP，远端原始结果保留；Git仅保存小型证据。

---

以下均为历史记录；RUNNING / NOT_SELECTED 等较早状态不代表当前验收状态。

## 2026-10-01 Stage A 运行监控

冻结formal runner不变，正在执行validation/primary。运行管理与只读备份工具位于`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/`；`backup_snapshot.py`交互输入SSH凭据，验科学source和结果identity后做原子本地备份，新增工具不属于冻结算法source集合。入口：`docs/implementation_records/STEP_06_3D_FORMAL_VALIDATION_STAGE_A.md`。没有新增科研方法模块。

## 2026-10-01 STEP 6.3D BLOCKER CLOSURE

新增 `code/scripts/close_step6_3d_pre_validation_blockers_v1.py` 负责B1语义、历史TRAIN完整性、身份桥、旧新runner等价及final Go/No-Go；`run_step6_3d_formal_cpu_matrix_v1.py`新增阶段/summary/provenance检查。旧 `audit_step6_3d_pre_validation_v1.py` CLI绑定旧source与NO_GO历史快照，不对新source直接重跑；本次新审计复用其未改的局部oracle。 依据：`docs/contracts/PIJWM_STEP_06_3D_VALIDATION_STAGES_AND_CEM_UPDATE_SEMANTICS_V1.md`、`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_BLOCKER_CLOSURE.md`。

## 2026-10-01 Validation 前审计工具

`code/scripts/audit_step6_3d_pre_validation_v1.py` 只用合成 TRAIN-only CPU fixture 与现有 TRAIN raw，生成概率/预算/随机顺序/统计 oracle 和 NO_GO 收据；不调用 formal runner、不读取 Validation outcome。证据入口 `code/artifacts/protocols/pi_jwm_step6_3d_pre_validation_audit_v1_20261001/09_pre_validation_audit_receipt.json`；原搜索源码未改。

# 模块导航地图

## 2026-09-30 STEP 6.3D-PREFLIGHT-PATCH 增量

`step6_3d_objective_anchor_patch_v1.py` 静态同层哈希替换零 cohort；对应 builder、replacement sidecar replay 和 eligibility audit 在 `code/scripts/`。`step6_1_trained_candidate_rollout_v1.py::rollout_one_step_batch` 与串行共用转移准备；`step6_3d_fixed_budget_search_v1.py` 可选批量 wavefront，继续使用 6.3C 的预算/cache。真实 TRAIN 检查脚本分别生成 21 一步等价与吞吐、22 H4 支持、23 四步等价；25 接受收据没有方法选择含义。

## 2026-09-29 STEP 6.3D（方法比较进行中）

- `code/src/pi_jwm/step6_3d_anchor_selection_v1.py`：split 内候选数对数四分位、Comp-base 与 sample-id hash 锚点选择。
- `code/src/pi_jwm/step6_3d_structured_proposal_v1.py`：同一五层动态 mask 提议分布；HRS/S-CEM/MH-CEM 仅更新范围不同。
- `code/src/pi_jwm/step6_3d_fixed_budget_search_v1.py`：共享 H4 搜索、现有预算/cache/rollout/Objective 接口。
- `code/src/pi_jwm/step6_3d_method_selection_v1.py`：TRAIN CEM 配置规则、Validation paired outcome 与 anchor-cluster bootstrap。
- `code/scripts/run_step6_3d_formal_cpu_matrix_v1.py`：可恢复的正式矩阵 runner；目前仅首条 TRAIN solve 已完成，不能用其选择方法。

## 2026-09-29 STEP 6.3B/6.3C-PATCH

- `code/src/pi_jwm/step6_3b_candidate_grammar_v1.py`：当前已有无线 Flow 的唯一 Task 绑定、TRAIN 结构条件下的选中任务数准入。
- `code/src/pi_jwm/step6_3c_candidate_domain_v1.py`：同一条件支持的符号计数和 lazy 子集枚举，含有 eligible Task 时的 Comm NOOP。
- `code/scripts/run_step6_3bc_train_self_replay_v1.py`：逐锚点保存 raw historical action、Planner-v1 projected action、被排除的 Comm/Route 行及拒绝原因。
- `code/scripts/build_step6_3bc_patch_acceptance_v1.py`：验证全量审计、残余分类和前后候选域收据。它不运行搜索器。

## 2026-09-29 STEP 6.3C

- `code/src/pi_jwm/step6_3c_candidate_domain_v1.py`: lazy state-conditioned CandidateDomain, structural-mode filtering, canonical Comm multiset counting, and binding through the frozen 6.3B admission path.
- `code/src/pi_jwm/step6_3c_search_protocol_v1.py`: search node/prefix contract and `B_WM` transition/cache accountant; no optimizer.
- `code/scripts/run_step6_3c_candidate_domain_audit_v1.py`: complete TRAIN static feasibility and descriptive Validation audit.
- `code/scripts/run_step6_3c_recursive_mechanism_smoke_v1.py`: bounded interleaved H1-H4 mechanism smoke and 6.1 equivalence receipt.

## 2026-09-29 STEP 6.3B

`step6_3b_candidate_grammar_v1.py` binds current causal/predicted state to Comm/Comp/shared-Mob action rows and validates a supplied `CandidateActionSequence`; `step6_3b_candidate_support_v1.py` labels TRAIN family/joint/temporal/causal/fixed-support axes from the frozen TRAIN catalog. `run_step6_3b_comm_support_boundary_audit_v1.py` creates the catalog and a separate descriptive validation receipt. The 6.0A adapter remains shared; no search optimizer exists in these modules.

## STEP 6.3A audit

- `code/scripts/run_step6_3a_candidate_support_audit_v1.py` scans Formal Raw and aligns temporal signatures using the accepted sample index; Comp reconstruction calls the existing deterministic CPU allocation rule.
- `code/artifacts/protocols/pi_jwm_step6_3a_candidate_support_audit_v1_20260928/` contains Comm/Comp/Mob, joint/temporal support, anchor search-size illustrations, H_sup boundary, security and acceptance receipts.
- `STEP_6_3A=PASS` means support evidence was measured. Independent family factorization is `NOT_SUPPORTED`; no optimizer or candidate method is implemented/selected.

## STEP 6.2B-PATCH 当前入口

- `code/src/pi_jwm/step6_0c_planner_action_domain_v1.py`：每 horizon 非空 Route 统一拒绝 `OUTSIDE_PLANNER_ROUTE_NOOP_ONLY_V1`；Comm/Comp/Mob 准入沿用原逻辑。
- `code/src/pi_jwm/step6_2b_planner_objective_scorer_v1.py`：五项目标和严格字典序，无公式更改；当前 `STEP_6_2B=PASS` 仅为 CPU 合同验收。
- `code/scripts/build_step6_2b_patch_route_noop_receipts_v1.py`：门控、Route 缺席编译、有效自由度、Comm 分母和冻结 checkpoint 的新机器收据。
- `code/tests/test_step6_0c_planner_action_domain_v1.py`、`test_step6_2b_planner_objective_scorer_v1.py`：Route no-op 和三种剩余动作族回归。下文 STEP 6.2B 条目是历史阻塞时的导航。

## STEP 6.2B 历史入口

- `code/src/pi_jwm/step6_2b_planner_objective_scorer_v1.py`：已给定 rollout 的 common `H_eff`、逐 Task/Horizon 五项目标与严格字典序；pending Flow Route 拒绝静默评分。验收状态为 `BLOCKED_ON_OBJECTIVE_SEMANTICS`。
- `code/scripts/run_step6_2b_objective_scorer_cpu_v1.py`、`build_step6_2b_objective_receipts_v1.py`：单非锁定 validation anchor 的冻结 checkpoint CPU 机制证据与收据。
- `code/tests/test_step6_2b_planner_objective_scorer_v1.py`：合同测试；Route admission/4.4 Host 冲突见实施记录。

## STEP 6.2A-CLOSURE

- Route v1 admission: `code/src/pi_jwm/step6_0c_planner_action_domain_v1.py::_validate_single_hop_route`
- Burden/readiness semantics: `code/src/pi_jwm/step6_2a_planner_objective_side_state_v1.py::transmission_burden`
- Closure receipts: `code/scripts/build_step6_2a_closure_receipts_v1.py`

## STEP 6.1 当前入口

- `code/src/pi_jwm/step6_1_trained_candidate_rollout_v1.py`：共同当前 belief、串行/批量 H4 递归推演、指纹和 action-response 摘要。
- `code/src/pi_jwm/step6_0a_candidate_generation_v1.py::compile_candidate_step`：在每步预测状态上包装未改的正式 `build_action`。
- `code/scripts/run_step6_1_trained_candidate_rollout_preflight_v1.py`：冻结 checkpoint、validation/Raw 身份、四族机制与 CPU 诊断的运行入口；机器收据在 `code/artifacts/protocols/pi_jwm_step6_1_trained_candidate_rollout_preflight_v1_20260928/`。
- `code/tests/test_step6_1_trained_candidate_rollout_v1.py`：合成合同测试；真实机制证据需查机器收据。

## STEP 6.0C 新入口

`code/src/pi_jwm/step6_0c_planner_action_domain_v1.py`：静态 CPU 预算证据、UAV 当前控制侧状态、六档域验证、联合支持分类、显式 HOLD fallback。`code/tests/test_step6_0c_planner_action_domain_v1.py`：合成 CPU 合同与原正式 adapter 11 tensor 等价。`code/scripts/build_step6_0c_planner_action_domain_v1.py`：五份可复核机器合同/收据。`step6_0a_candidate_generation_v1.py::compile_candidate` 只加 6.0C 域验证入口，训练 `build_action` 未改。

## 2026-09-26 STEP 6.0B 审计入口

`code/scripts/build_step6_0b_planner_action_feasibility_audit_v1.py` 和 `docs/implementation_records/STEP_06_0B_PLANNER_ACTION_FEASIBILITY_SOURCE_AUDIT.md` 定位 CPU/UAV 来源；机器凭证在 `code/artifacts/protocols/pi_jwm_step6_0b_planner_action_feasibility_audit_v1_20260926/`。AirFogSim 本地 `code/reference/AirFogSim/` 只读、无独立 Git 元数据；源码路径与逐文件哈希在凭证中，不能将 PI-JWM SHA 当成 AirFogSim SHA。

## 2026-09-26 新入口

STEP 6.0A：`code/src/pi_jwm/step6_0a_candidate_generation_v1.py`（CPU 候选结构、三态约束、固定支持、三后端接口、池、暖启动、正式动作编译器）；`code/scripts/step6_0a_candidate_contract_acceptance_v1.py`（合成合同 receipt）；正式 Trainer 仍通过 `step5_2_training_loop_v1.py` 导入 `build_step5_1d_unified_model_chain_v1.py::build_action`。旧 P6 Planner 不是当前接口。

> 当前实施入口先读 `docs/PIJWM_IMPLEMENTATION_TRACKER.md` 和 `docs/implementation_records/STEP_02_3_RAW_CONTRACT_CAUSAL_COMPLETENESS.md`。下表中的模型、训练和 P4 gate 是被审计的旧协议路径；它们不能自动代表新定义实现。

Source of truth：文件存在性、依赖和反向引用可查 `docs/registries/generated/python_dependency_map.json`；生命周期可查 `docs/CODE_INDEX.md`。本表用于决定下一步读哪些源码。

| 问题 | 当前入口 | 核心对象 | 分类 |
| --- | --- | --- | --- |
| 新定义实施状态 | `docs/PIJWM_IMPLEMENTATION_TRACKER.md` | Step/模块矩阵 | audit/current |
| STEP 5.6A CUDA smoke / validation | `code/scripts/run_step5_6a_gpu_smoke_v1.py`、`code/scripts/accept_step5_6a_gpu_readiness_v1.py`、`code/src/pi_jwm/step5_5_full_sharded_loader_v1.py` | H4 few-step GPU、trajectory-aware sampler、1104-window prior-only validation | current/GPU smoke and full validation passed；formal config pending；formal training false |
| STEP 5.5-PATCH full-shard consumption | `code/src/pi_jwm/step5_5_full_sharded_loader_v1.py`、`code/scripts/accept_step5_5_patch_cpu_v1.py` | 4416/1104 index、按需 shard/batch、H4 CPU Trainer/checkpoint | current/CPU acceptance；no formal training/GPU |
| STEP 5.5-PATCH Return/lifecycle audit | `code/src/pi_jwm/step5_5_fixed_support_audit_v1.py`、`code/src/pi_jwm/step5_5_lifecycle_repair_v1.py`、`code/scripts/audit_step5_5_patch_v1.py` | target-only Return birth 检测、Raw 213 次同对象集合修复审计 | current/audit |
| STEP 5.5 Formal Dataset collector/builder | `code/scripts/collect_step5_5_formal_raw_v1.py`、`code/scripts/build_step5_5_formal_dataset_v1.py` | 60×96 Raw、H2/L4 sharded five-package build、coverage/hash/acceptance | current/accepted formal dataset |
| STEP 5.5 CPU interface acceptance | `code/scripts/step5_5_formal_dataset_cpu_acceptance_v1.py` | FormalTrainingInterface → `runtime/` 1+1 subset → Step52Trainer → H4 optimizer/validation/checkpoint | historical mini smoke；no full-shard proof |
| Step 1 详细证据 | `docs/implementation_records/STEP_01_AUDIT.md` | 定义—实现—验证 | audit/current |
| Raw 因果合同 | `code/src/pi_jwm/raw_trajectory_causal_contract_v1.py` | future-task 分区、canonical acceleration、slot outcome 聚合 | current/frozen raw |
| Step 2.3 真实 runner | `code/scripts/run_step2_3_real_airfogsim_raw_contract_finalization_v1.py` | 真实字段、return route 与因果验收 | current/evidence |
| Step 2.4 通信 runner/observer | `code/scripts/run_step2_4_real_airfogsim_communication_outcome_semantics_v1.py`, `code/scripts/run_p2_single_step_collector_preflight_v1.py` | wired/wireless split、total 与 empty/missing 验收 | current/evidence |
| STEP 4.1 PI graph mapping | `code/src/pi_jwm/step4_1_pi_graph_mapping_v1.py`、mapping artifact | 对象/字段/关系、gap、forbidden placement、旧实现冲突 | current/frozen mapping |
| STEP 4.2A graph input extension | `code/src/pi_jwm/step4_2a_graph_input_extension_v1.py`、Step 4.2A artifact | existing-source Raw amendment、Sample/preprocessing/Tensor | current/complete；no graph object |
| STEP 4.2B Flow source audit | `code/src/pi_jwm/step4_2b_stateful_flow_source_audit_v1.py`、Step 4.2B artifact | source evidence / gap verdict only | current/audit complete；`FLOW_CONTRACT_NOT_YET_SUPPORTED`; no graph object |
| STEP 4.2C-C Flow Sample/Tensor | `code/src/pi_jwm/step4_2c_c_flow_sample_tensor_v1.py`、`code/scripts/build_step4_2c_c_flow_sample_tensor_v1.py`、Step 4.2C-C artifact | C-B Raw logical Flow/Carrying → Sample/Tensor, presence-aware masks, train-only normalization, full History/target semantic equality | current/frozen additive extension；target carrying is future ground truth only；no graph object/model |
| STEP 4.3A Typed Dual-Graph Builder | `code/src/pi_jwm/step4_3a_typed_dual_graph_builder_v1.py`、`code/scripts/build_step4_3a_typed_dual_graph_builder_v1.py`、Step 4.3A artifact | frozen current Tensor → 11 typed Physical/Information/cross-domain blocks | current/frozen representation builder；development topology not research-frozen；no encoder/model |
| STEP 4.3B Dual-Graph Encoder | `code/src/pi_jwm/step4_3b_dual_graph_encoder_v1.py`、`code/scripts/build_step4_3b_dual_graph_encoder_v1.py`、Step 4.3B artifact | frozen History + current typed graph → aligned `Z_t^{PI,L_g}` | current/frozen untrained encoder；not `xi_t^Lat`/World Model |
| STEP 4.4 Structured RSSM World Model | `code/src/pi_jwm/step4_4_structured_rssm_world_model_v1.py`、`code/scripts/build_step4_4_structured_rssm_world_model_v1.py`、Step 4.4 artifact | structured prior/posterior、local Action routing、vehicle/CSI dynamics、known stochastic outage、Return tri-state、valid-predecessor DAG、terminal Flow status、dynamic graph recursive rollout、prior-only latent initialization | COMPLETE / FROZEN；untrained CPU model evidence；5.1B/5.2 consumes it；no formal training/Planner |
| STEP 5.0 Definition 05 Decision Contract | `docs/contracts_PIJWM_DEFINITION_05_LOSS_TRAINING_EVALUATION_V1.md`、`docs/implementation_records/STEP_05_0_DEFINITION_05_DECISION_FREEZE.md` | 10 项 researcher decisions、旧实现复用审计、STEP 5.1 target/mask/unit前置条件 | DECISION FROZEN |
| STEP 5.1A-PATCH Future Motion / CSI Target Contract | `code/src/pi_jwm/step5_1a_motion_csi_target_contract_v1.py`、`code/scripts/build_step5_1a_motion_csi_target_contract_v1.py`、`code/artifacts/protocols/pi_jwm_step5_1a_motion_csi_target_contract_v1_20260921/` | local one-step Vehicle Motion、current physical input-slot alignment、future outcome CSI、current model relation-slot/identity/endpoint/type/RB alignment、component masks、frozen normalization、raw bridge、NPZ/receipt | COMPLETE / FROZEN FOR TARGET CONTRACT；non-locked development evidence；当前模型未读取 |
| STEP 5.1B-PATCH posterior/loss/metric integration | `code/src/pi_jwm/step5_1b_posterior_loss_metric_v1.py`、`code/scripts/build_step5_1b_posterior_loss_metric_receipt_v1.py`、`code/artifacts/protocols/pi_jwm_step5_1b_posterior_loss_metric_v1_20260921/` | per-horizon target encoders、mask evidence、family-specific future teachers、真实 STEP 4.4 prior/decoder、per-dim KL/free bits、raw-unit metrics、12-sample receipt | COMPLETE / FROZEN FOR CPU DEVELOPMENT PRIMITIVES + PAIRED INTEGRATION；5.2 CPU loop consumes it；full training/GPU NOT STARTED |
| STEP 5.2 training loop | `code/src/pi_jwm/step5_2_training_loop_v1.py`、`code/scripts/run_step5_2_training_loop_smoke_v1.py`、`code/tests/test_step5_2_training_loop_v1.py`、`code/artifacts/protocols/pi_jwm_step5_2_training_loop_v1_20260922/` | Stage 1 future teacher、current-observation posterior initialization、Stage 2 prior recursive curriculum、KL schedule、joint optimizer audit、global mask-normalized prior-only validation、identity-safe checkpoint/resume、receipt | COMPLETE / FROZEN FOR CPU DEVELOPMENT TRAINING-LOOP INTEGRATION；full training/GPU/formal Dataset/Planner/locked_test NOT STARTED |
| Historical Loss / Metrics / GPU Runner | `formal_world_model_loss_v1.py`、`formal_world_model_metrics_v1.py`、`run_formal_dual_graph_gpu_train_v1.py` | 局部 masked reduction/KL/metric/logging/checkpoint模式可参考 | HISTORICAL_ONLY as complete pipeline；不得直接运行新 Definition 05 |
| 当前模型如何递推 | `code/src/pi_jwm/formal_entity_aligned_rssm_world_model_v1.py` | `FormalEntityAlignedRSSMWorldModel.forward()` | model/current |
| 双图如何传播 | `code/src/pi_jwm/formal_dual_graph_world_model_v1.py` | `FormalDualGraphWorldModel.forward()` | model/current |
| 图与跨图算子 | `code/src/pi_jwm/formal_graph_ops_v1.py` | physical/information/coupling functions | model/support |
| 规则如何更新 | `code/src/pi_jwm/formal_deterministic_rule_layer_v1.py` | `DeterministicRuleLayer.forward()` | model/current |
| 运动输入如何生成 | `code/src/pi_jwm/formal_motion_state_v1.py` | `derive_causal_node_motion()` | data/current |
| 数据 split 如何封存 | `code/src/pi_jwm/formal_airfogsim_dataset_v1.py` | `require_split_access()` | data/current |
| window 如何组装 | `code/src/pi_jwm/formal_airfogsim_window_v1.py` | `FormalAirFogSimWindowDataset` | data/current |
| loss 如何计算 | `code/src/pi_jwm/formal_world_model_loss_v1.py` | `formal_world_model_loss()` | training/current |
| metrics 如何定义 | `code/src/pi_jwm/formal_world_model_metrics_v1.py` | `metric_registry()`, `FormalMetricAccumulator` | evaluation/current |
| P4 gate 如何判断 | `code/src/pi_jwm/formal_p4_gate_v1.py` | `evaluate_p4_checkpoint_gates()` | evaluation/current |
| 正式训练如何启动 | `code/scripts/run_formal_p4_entity_rssm_gpu_v1.py` | `validate_prerequisites()`, `main()` | experiment/current |
| 通用训练循环 | `code/scripts/run_formal_dual_graph_gpu_train_v1.py` | `run_formal_training()` | training/current |
| CPU 机制门 | `code/scripts/run_formal_entity_aligned_rssm_consistency_audit_v1.py` | audit entry | audit/current |
| GPU batch 门 | `code/scripts/run_formal_p4_entity_rssm_gpu_batch_probe_v1.py` | probe entry | audit/current |
| 后续规划原型 | `code/src/pi_jwm/formal_candidate_rollout_planner_v1.py` | `FormalCandidateRolloutPlanner` | prototype/P6 closed |
| 项目知识查询 | `code/scripts/query_project_knowledge_v1.py` | CLI `--query` | support/current |
| 知识索引生成 | `code/scripts/build_project_knowledge_index_v1.py` | `build_outputs()`, `--check` | support/current |

## 目录职责

- `code/src/pi_jwm/`：可复用框架实现。
- `code/scripts/`：运行、构建、训练和审计入口。
- `code/tests/`：单元、合同、回归和机制测试。
- `code/reference/AirFogSim/`：第三方参考仿真器，不是 PI-JWM 主体。
- `code/artifacts/`：数据、实验、checkpoint 和 audit；只有状态、manifest 与证据闭合后才能支持结果声明。
- `docs/registries/`：导航注册表，不建立正式结果。
- Model-ready sample contract: `code/src/pi_jwm/model_ready_sample_contract_v1.py`; STEP 3.1F schema/checks include past action/outcome, History union index, anchor visibility plus unified Future Action index namespace, history relation/DAG/flow alignment and round-trip.
- Future action reference audit: `code/scripts/audit_step3_1f_future_action_references_v1.py`; observation-only scan, does not drop windows or decide future-object representation.
- STEP 3.3F CPU tensor collation: `code/src/pi_jwm/step3_3_model_input_tensor_v1.py`; JSON sample -> semantically complete fixed-shape Observation/Past Outcome/Action/Target arrays with stable index, fixed vocab, mask/padding and validation receipt. Not consumed by a graph/model yet.
- STEP 4.1 mapping builder/validator: `code/scripts/build_step4_1_pi_graph_mapping_v1.py` and `pi_jwm.step4_1_pi_graph_mapping_v1.validate_mapping_checks`; audit-only, no graph construction.
- STEP 4.2A builder/validator: `code/scripts/build_step4_2a_graph_input_extension_v1.py` and `pi_jwm.step4_2a_graph_input_extension_v1`; versioned existing-source input extension, no graph construction/model read path.
- STEP 4.2C-B Ledger/Raw amendment: `code/src/pi_jwm/step4_2c_b_causal_flow_ledger_raw_v1.py` and `code/scripts/build_step4_2c_b_causal_flow_ledger_raw_v1.py`; logical destination provenance, single-Flow multi-hop continuity, E2E conservation and acceptance receipt. No Sample/Tensor or graph construction.
- STEP 4.2C-C Flow Sample/Tensor: `code/src/pi_jwm/step4_2c_c_flow_sample_tensor_v1.py` and `code/scripts/build_step4_2c_c_flow_sample_tensor_v1.py`; independent logical Flow namespace, carrying state, target isolation, presence-aware train-only normalization, full four-way Sample→Tensor semantic equality, overflow/round-trip/tamper receipt. No graph construction or model read path.
- Raw DAG capture amendment: `code/scripts/run_step2_3_real_airfogsim_raw_contract_finalization_v1.py::_capture`; source `airfogsim_full_dual_graph_observer_v1._extract_dag_edges`.

- STEP 5.1C unified lineage builder: `code/scripts/build_step5_1c_unified_development_bundle_v1.py`; emits slot-wise identity audit, no-prefix capacity proof, unified dev_train normalization stats, tensor contract, deterministic/serialization receipt. It is COMPLETE/FROZEN FOR DEVELOPMENT and is consumed by the 5.1D CPU paired graph/encoder/world-model path.
- STEP 5.2 CPU training loop: `code/src/pi_jwm/step5_2_training_loop_v1.py`; consumes the 5.1D unified state/action adapter and 5.1B loss primitives. `run_step5_2_training_loop_smoke_v1.py` writes the 8/4 development CPU evidence. It does not perform tiny-data overfit, full training, GPU, formal Dataset, baseline, Planner or locked_test.
- STEP 5.4 formal interface/readiness: `code/src/pi_jwm/step5_4_formal_training_readiness_v1.py` and `code/scripts/step5_4_gpu_training_readiness_v1.py`; manifest-driven split/provenance/action audit and CPU-only receipts. It does not build formal data or execute CUDA.

## 历史代码定位

不要按文件名猜是否弃用。先查 `docs/registries/historical_method_registry.json`，再查 `docs/registries/generated/archive_candidate_registry.csv` 和依赖图。211 个历史候选当前只做逻辑归档，未物理移动。

Unverified：未在依赖图、当前 runner、config 或实验 manifest 中出现的模块，不得仅凭名称说成当前执行路径。
# STEP 5.1D module integration（2026-09-22）

`code/scripts/build_step5_1d_unified_model_chain_v1.py` 复用 4.2C package API、4.3A builder、4.3B encoder、4.4 Structured RSSM 与 5.1B primitives；新增 focused test 覆盖 package roundtrip、pairing、action mapping、hardcoded-index/optimizer guard 和 receipt tamper。
# STEP 6.2A — objective source audit

- Audit runner: `code/scripts/run_step6_2a_planner_objective_semantics_audit_v1.py`
- Focused test: `code/tests/test_step6_2a_planner_objective_audit_v1.py`
- Objective target contract: `docs/contracts/PIJWM_STEP_06_2_PLANNER_OBJECTIVE_CONTRACT_V1.md`
- Baseline metric interface: `docs/contracts/PIJWM_BASELINE_SYSTEM_METRIC_INTERFACE_V1.md`
- Evidence bundle: `code/artifacts/protocols/pi_jwm_step6_2a_planner_objective_semantics_audit_v1_20260928/`

These files audit and record semantics; there is no candidate scorer or ranking implementation in this Step.
# 2026-09-28 STEP 6.2A-PATCH modules

`code/src/pi_jwm/step6_2a_planner_objective_side_state_v1.py`：Planner-only Task/Route 元数据、当前对齐、时间推进、support 边界和路线分歧检测；无 objective scorer。`step6_2a_throughput_metric_v1.py`：未来 PI-JWM/Baseline 共用真实 Flow/Outcome 吞吐提取器。`code/scripts/replay_step6_2a_patch_deadline_sidecar_v1.py`：单条非锁定 Formal Validation 因果重放；`build_step6_2a_patch_readiness_v1.py`：机器回执与就绪矩阵。4.2C-C 路线数组与 4.4 跨跳规则冲突详见 PATCH 实施记录。
2026-09-30：`code/scripts/run_step6_3d_one_cpu_solve_v1.py` 保留 CPU 路径并接入 CUDA FP32、主机搜索状态存储和 execution identity；`run_step6_3d_formal_cpu_matrix_v1.py` 接收冻结 GPU config 并严格校验 resume。迁移/身份、吞吐、小规模 smoke、接受收据分别见 `verify_step6_3d_3080ti_migration_v1.py`、`run_step6_3d_gpu_throughput_v1.py`、`run_step6_3d_3080ti_formal_gpu_smoke_v1.py`、`build_step6_3d_3080ti_acceptance_v1.py`。
