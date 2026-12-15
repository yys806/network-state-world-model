当前阶段和待决事项从 [PI-JWM 进度](../records/进度.md) 与 [阶段计划](../records/Plan.md) 进入。下列按日期保留旧阶段的记录索引。

<!-- PIJWM R2-09A 2026-10-28 -->
## 2026-10-28 — R2-09A 确定性 CPU 闭环入口

R2-09A 新增独立 CPU 服务/任务生命周期引擎、工程夹具、15 项专项测试和机器验收。它复用 R2-08 记录校验，按 `packet_id` 累计并区分理论容量与 synthetic 交付；真实 AirFogSim 无线与检测仍未运行。

报告：`docs/implementation_records/STEP_R2_09A_DETERMINISTIC_CPU_SERVICE_LIFECYCLE.md`；回执：`code/artifacts/audit/pi_jwm_r2_09a_deterministic_cpu_service_20261027/result.json`。
<!-- END PIJWM R2-09A -->

<!-- PIJWM R2-08 2026-10-27 -->
## 2026-10-27 — R2-08 新场景合同检索入口

本条是增量导航，不声称生成知识索引已更新。场景/时间规则、来源边界、包粒度比较、任务4前置条件见下列合同、报告及最终机器回执。

合同：docs/contracts/PIJWM_SCENARIO_CONTRACT_V1.md；报告：docs/implementation_records/STEP_R2_08_SCENARIO_CONTRACT_INTERFACES.md；最终验收：code/artifacts/audit/pi_jwm_r2_08_scenario_contract_20261027/final_acceptance_v2/result.json。无数据集访问、GPU、训练或locked_test；只完成任务3合同，不自动开始任务4。
<!-- END PIJWM R2-08 -->

<!-- V2U4REAL R2-07 2026-10-27 -->
## 2026-10-27 — R2-07轨迹时钟与无线服务证据入口

本轮报告与机器回执分别记录软件PASS和物理BLOCKED；当前源版本以本地HEAD和SHA为准，远端缺少未推送提交不代表成果不存在。

记录：docs/implementation_records/STEP_R2_07_AIRFOGSIM_TRAJECTORY_CLOCK_RADIO_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_airfogsim_r2_07_20261027/result.json。只用合成CPU输入，无数据集读取、GPU、训练、非train访问、下载或vendor修改；任务3/4本轮NOT_RUN，不自动启动。
<!-- END V2U4REAL R2-07 -->

<!-- V2U4REAL R2-06 2026-10-27 -->
## 2026-10-27 — R2-06 数据审计入口

最新数据审计见实施记录和result.json：实际RGB=0；相机元数据64组；真实同步/标定和正式基线仍有阻塞。原生数据不能覆盖完整多车/区域任务/通信调度系统。

实施记录：docs/implementation_records/STEP_R2_06_V2U4REAL_RGB_LIDAR_MODALITY_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_r2_06_20261027/result.json。仅train/CPU审计；GPU、训练、模型推理、validation/test/locked_test和新下载均未执行。
<!-- END V2U4REAL R2-06 -->

<!-- V2U4REAL R2-05B 2026-10-27 -->
## 2026-10-27 — STEP R2-05B 感知接口与 AirFogSim 软件接入

当前最新工程入口：固定真实 LiDAR 帧→严格读取→Mock 感知合同→AirFogSim TaskManager 应用任务记录。`airfogsim` conda CPU smoke PASS；通信 `data_size=0`，无线仍阻塞；不代表新 PI-JWM 场景或真实检测性能。

实施记录：`implementation_records/STEP_R2_05B_V2U4REAL_PERCEPTION_AIRFOGSIM_INTERFACE.md`；合同草案：`contracts/PIJWM_V2U4REAL_PERCEPTION_INTERFACE_CONTRACT_DRAFT_V1.md`；机器证据：`code/artifacts/audit/v2u4real_r2_05b_20261027/airfogsim_cpu_smoke_20261027/acceptance.json`。
<!-- END V2U4REAL R2-05B -->

<!-- V2U4REAL R2-05A 2026-10-27 -->
## 2026-10-27 — STEP R2-05A 感知基线审计（草案待审）

R2-05A为当前最新有限审计：有源码/配置/五帧字段证据，不是感知基线运行或训练准入。由下列实施报告和机器回执定位。

实施记录：docs/implementation_records/STEP_R2_05A_V2U4REAL_BASELINE_DATA_EVAL_AUDIT.md；草案：docs/contracts/PIJWM_PERCEPTION_BASELINE_DATA_EVAL_CONTRACT_DRAFT_V1.md；机器证据：code/artifacts/audit/v2u4real_r2_05a_20261027/result.json。未用GPU/locked_test/训练/推理服务；无正式标签写回。
<!-- END V2U4REAL R2-05A -->

<!-- V2U4REAL R2-04C 2026-10-27 -->
## 2026-10-27 — STEP R2-04C 官方标签合并规则冻结

方案B已由研究者明确选择并冻结：同ID冲突时UAV覆盖车辆，车辆独有和UAV独有对象保留。该规则是implementation-faithful policy，不声称与论文所有文字一致。五帧内存模拟通过，原始YAML未写回；不启动R2-05、GPU或locked_test。

详见 [R2-04C实施记录](implementation_records/STEP_R2_04C_V2U4REAL_LABEL_MERGE_POLICY.md) 和正式合同 `docs/contracts/PIJWM_V2U4REAL_LABEL_MERGE_POLICY_V1.md`；机器结果 `code/artifacts/audit/v2u4real_r2_04c_20261027/result.json`。
<!-- END V2U4REAL R2-04C -->

<!-- V2U4REAL R2-04B 2026-10-26 -->
## 2026-10-26 — STEP R2-04B 五帧内部几何审计完成

R2-04B 固定五帧20文件身份/读取及官方变换数学检查5/5通过；8次同ID中心距离0.129–1.113代码单位，尺寸跨端存在稳定差异，仅支持有限内部一致性。真实物理对齐NOT_ESTABLISHED；无GPU/locked_test/回放/训练/ICP。

详见 [R2-04B 实施记录](implementation_records/STEP_R2_04B_V2U4REAL_MULTI_FRAME_COORDINATE_CONSISTENCY.md)；实测以 `code/artifacts/audit/v2u4real_r2_04b_20261026/result.json` 为准。坐标合同已分层记录，但轴向/标定/物理时钟未独立核验；不自动开放R2-05。
<!-- END V2U4REAL R2-04B -->

<!-- V2U4REAL R2-04A 2026-10-26 -->
## 2026-10-26 — STEP R2-04A 单帧数学诊断完成，物理对齐未建立

固定 train 单帧 1752814590.2 的官方 list/list 相对变换及全点正逆/距离检查 PASS；标注仅 official_code_interpretation_only，真实物理对齐 NOT_ESTABLISHED。无 GPU、locked_test、回放或训练。

详见 [R2-04A 实施记录](implementation_records/STEP_R2_04A_V2U4REAL_SINGLE_FRAME_GEOMETRY.md)；原始证据 `code/artifacts/audit/v2u4real_r2_04a_20261026/result.json`。先前 R2-03 的“未执行真实变换”仅描述其历史时点；本轮新授权只完成有限诊断，没有解除 R2-04 物理验收阻塞。
<!-- END V2U4REAL R2-04A -->

<!-- V2U4REAL R2-03 2026-10-26 -->
## 2026-10-26 — V2U4Real 数据合同与证据核验（总体 BLOCKED）

16 个候选文件键的车辆/UAV Ouster PCD 与 YAML 读取检查通过；本地没有物理时间戳，真实跨端同步未核验。两组车辆 PCD 字节与解码点云完全重复；坐标/标注合同仍有关键歧义。R2-04 真实坐标变换准入不满足；没有进行变换、融合、仿真或训练。

详见 [R2-03 实施记录](implementation_records/STEP_R2_03_V2U4REAL_DATA_CONTRACT_AUDIT.md) 与机器回执；本条仅作导航。
<!-- END V2U4REAL R2-03 -->

<!-- V2U4REAL R2-02 2026-10-26 -->
## 2026-10-26 — V2U4Real 完整真实样本准备（总体 BLOCKED）

R2-02 两个固定官方 train 包大小/SHA 通过，提取 16 个发布序列连续共同 Ouster/YAML key（64 文件），读取/结构 PASS；物理时钟/配对误差与标定方向仍 BLOCKED，合格物理配对 0。车辆 PCD 有两组不同 key 的字节重复，原因待核验。无真实变换/回放/训练，GPU/locked_test 未使用。

详见 [R2-02 实施记录](implementation_records/STEP_R2_02_V2U4REAL_COMPLETE_SAMPLES.md)；结论以实际文件和机器审计为准。
<!-- END V2U4REAL R2-02 -->

<!-- V2U4REAL R2-01 2026-10-26 -->
## 2026-10-26 — 真实训练数据与官方资料准备

R2-01 只完成真实数据/官方资料准备的可执行范围：官方 train 包公开可访问，时间/坐标原则及源码调用链有依据；只限量取得 2 个完整真实 PCD，UAV Ouster 可读，车辆 M1 含非有限值被拒绝。没有 YAML，合格连续配对数 0，总状态 BLOCKED；未做变换/回放/信道/服务/训练，GPU/locked_test 未使用。

详见 [R2-01 实施记录](implementation_records/STEP_R2_01_V2U4REAL_DATA_PREPARATION.md)；本条仅作导航，以原始文件、来源和审计为准。
<!-- END V2U4REAL R2-01 -->

<!-- V2U4REAL R1 2026-10-25 -->
## 2026-10-25 — 车—UAV 数据/仿真接口第一轮审计

本轮仅验证 V2U4Real × AirFogSim 的第一轮 CPU 接口。A/B/C/D 总状态 BLOCKED，E NOT_RUN；真实环境中人工绝对轨迹回放、网格、V2I/U2I 数组和固定种子重复的限定检查 PASS。没有真实数据接入验收、检测服务或新世界模型；未用 GPU/训练/locked_test。

详见 [STEP_V2U4REAL_AIRFOGSIM_R1.md](implementation_records/STEP_V2U4REAL_AIRFOGSIM_R1.md)。这些条目只作导航，结论以执行证据为准。
<!-- END V2U4REAL R1 -->


> 2026-10-23 记忆入口：研究场景已切换，方向依据为只读笔记 `D:\shen\OB\科研\PKU\PIJWM\PPT\10.23.pptx` + `组会笔记\1021组会.md`；本索引其余内容描述旧场景实现历史。文件地图、来源优先级与恢复流程见 [PROJECT_MEMORY_AND_SOURCES.md](PROJECT_MEMORY_AND_SOURCES.md)。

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

# PI-JWM 项目索引

> 2026-10-01 当前：PRE_VALIDATION_BLOCKER_CLOSURE=PASS，PRE_VALIDATION_AUDIT=PASS，VALIDATION_GO。研究者已明确CEM更新门统计当前轮实际完成的不同可评分四步候选；历史重采样可计入，retained-only不计入，原solver无改动。runner已分primary/diagnostic，1024完成后硬停止，256/512另行授权；六类配对统计及Return/scorer诊断完整。旧TRAIN 768 raw/log/05/06及原执行身份保持，TRAIN_REUSE_VALID=true、TRAIN_RERUN_REQUIRED=false，两种CEM仍(4,0.1)。新3080Ti Validation身份单独冻结。VALIDATION_RESULT_COUNT=0，VALIDATION_COMPARISON=NOT_STARTED，SEARCH_METHOD=NOT_SELECTED，locked_test=false；future Return-birth限制保留。唯一下一动作是研究者审阅并单独授权Stage A；本次不启动GPU或Validation。 入口：`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_BLOCKER_CLOSURE.md` / `code/artifacts/protocols/pi_jwm_step6_3d_pre_validation_blocker_closure_v1_20261001/08_final_pre_validation_acceptance.json`。

> 2026-10-01 当前：STEP 6.3D Validation 前审计完成：PRE_VALIDATION_AUDIT=BLOCKED、VALIDATION_NO_GO。数学、预算/缓存、batch16四步可完成性、随机/顺序独立性及统计 oracle 通过；CEM 旧候选重放触发更新的“newly”定义待研究者确认，runner 缺六类配对/Return/scorer 汇总与 Stage A 停止门。TRAIN MH-vs-S=26胜/58平/12负，仅诊断。TRAIN closure PASS 和两种 (4,0.1) 配置保留；Validation=0、SEARCH_METHOD=NOT_SELECTED、locked_test=false，future Return birth 限制不变。唯一下一动作是明确语义并授权必要修补后再审计；本次不启动 GPU/Validation。 入口：`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_SCIENTIFIC_IMPLEMENTATION_AUDIT.md` / `code/artifacts/protocols/pi_jwm_step6_3d_pre_validation_audit_v1_20261001/09_pre_validation_audit_receipt.json`。

> 2026-10-01 当前关口：`STEP_6_3D_FORMAL_TRAIN_TUNING_CLOSURE=PASS`。768 份 TRAIN 原始结果和本机 SHA 归档已验收，两种 CEM 的参数各为 `(4,0.1)`；Validation 未开始、搜索方法未选。入口：`docs/implementation_records/STEP_06_3D_FORMAL_TRAIN_TUNING_CLOSURE.md` 与 `code/artifacts/protocols/pi_jwm_step6_3d_fixed_budget_search_v1_20260929/train_tuning_closure_acceptance.json`。future Return birth 支持边界保留。

> 2026-09-30 当前关口：STEP 6.3D-PREFLIGHT-PATCH 的静态 Objective 资格、TRAIN-only H4 支持诊断和 CPU batch 等价已通过；正式 6.3D 搜索方法比较暂停，方法未选。入口：`docs/implementation_records/STEP_06_3D_PREFLIGHT_PATCH_OBJECTIVE_H4_BATCH.md` 与 `code/artifacts/protocols/pi_jwm_step6_3d_fixed_budget_search_v1_20260929/25_preflight_patch_acceptance.json`。

> 2026-09-29 STEP 6.3B/6.3C-PATCH：研究者批准 Comm 在当前已有无线 Flow 唯一绑定任务中按 TRAIN 通信结构条件数量选子集；Route 依赖的历史 Comm 行只在投影审计中排除，原始 TRAIN 不变。当前代码、合同和机器入口见 `implementation_records/STEP_06_3BC_PATCH_COMM_TASK_SELECTION_TRAIN_SELF_REPLAY_AUDIT.md`、`code/artifacts/protocols/pi_jwm_step6_3c_candidate_search_protocol_v1_20260929/07_step6_3bc_patch_acceptance.json`。不含优化器或闭环。

> 2026-09-29 STEP 6.3B（当前）：Planner v1 候选语法和 Formal TRAIN 支持准入见 `contracts/PIJWM_STEP_06_3B_STRUCTURED_CANDIDATE_GRAMMAR_V1.md`、`implementation_records/STEP_06_3B_STRUCTURED_CANDIDATE_GRAMMAR_AND_SUPPORT_POLICY.md`；源码 `code/src/pi_jwm/step6_3b_candidate_grammar_v1.py` 与 `step6_3b_candidate_support_v1.py`。仅语法/准入，不含优化器、性能或闭环。

> 2026-09-28 STEP 6.3A（当前）：`STEP_6_3A=PASS` 仅表示 Formal TRAIN 候选支持审计完成；Comm/Comp/Mob 联合结构不支持独立因子化，Candidate Method 仍待研究者决定。记录与收据：`implementation_records/STEP_06_3A_CANDIDATE_SUPPORT_AND_SEARCH_ARCHITECTURE_AUDIT.md`、`code/artifacts/protocols/pi_jwm_step6_3a_candidate_support_audit_v1_20260928/`。

> 2026-09-28 STEP 6.2B-PATCH（当前）：Planner v1 Route 仅显式 no-op；`STEP_6_2B=PASS` 仅为 CPU Objective scorer/比较器合同。入口：`implementation_records/STEP_06_2B_PATCH_ROUTE_NOOP_CLOSURE.md`、`code/src/pi_jwm/step6_0c_planner_action_domain_v1.py`、`code/artifacts/protocols/pi_jwm_step6_2b_patch_route_noop_v1_20260928/`。下方 6.2B BLOCKED 为历史状态。

> 2026-09-28 STEP 6.2B：Objective scorer/comparator 的固定支持 CPU 机制已实现，Comm effort RB 分母已核正；pending Route 与同路径 Host 语义冲突使验收 `BLOCKED_ON_OBJECTIVE_SEMANTICS`。见 `implementation_records/STEP_06_2B_PLANNER_OBJECTIVE_SCORER_AND_COMPARATOR.md` 与对应 13 份机器 receipt。无 Planner 性能或闭环结果。

> 2026-09-28 STEP 6.1：冻结训练模型上的 H4 候选推演机制入口见 `implementation_records/STEP_06_1_TRAINED_WORLD_MODEL_CANDIDATE_ROLLOUT_PREFLIGHT.md`；源码 `code/src/pi_jwm/step6_1_trained_candidate_rollout_v1.py`、CPU 运行脚本与七份 `code/artifacts/protocols/pi_jwm_step6_1_trained_candidate_rollout_preflight_v1_20260928/` 收据。无 objective/winner/闭环性能结论。

> 2026-09-28 STEP 6.2A-CLOSURE：no-retrain checkpoint acceptance、Planner v1 single-hop Route domain 与 `STEP_6_2B_READINESS=READY_FOR_SINGLE_HOP_SCORER_IMPLEMENTATION` 收口入口见 `implementation_records/STEP_06_2A_CLOSURE_NO_RETRAIN_SINGLE_HOP_PLANNER_V1.md` 和 `code/artifacts/protocols/pi_jwm_step6_2a_closure_single_hop_v1_20260928/`；无 scorer、ranking、baseline、closed-loop 或性能结论。

> 2026-09-26 STEP 6.0C：Planner v1 静态 CPU 预算、UAV 六档操作域与 CPU 合同验收见 `contracts/PIJWM_STEP_06_0C_PLANNER_ACTION_DOMAIN_V1.md`、`implementation_records/STEP_06_0C_PLANNER_ACTION_DOMAIN_V1.md`；五份机器凭证在 `code/artifacts/protocols/pi_jwm_step6_0c_planner_action_domain_v1_20260926/`。无模型候选 rollout 或性能结果。

> 2026-09-26 STEP 6.0B：CPU/UAV 可行性来源审计见 `implementation_records/STEP_06_0B_PLANNER_ACTION_FEASIBILITY_SOURCE_AUDIT.md`；五份机器凭证在 `code/artifacts/protocols/pi_jwm_step6_0b_planner_action_feasibility_audit_v1_20260926/`。静态容量不等于动态可用量，UAV 配置/数据范围不等于硬边界，两项 UNKNOWN 保留。

> 2026-09-26 当前增量：STEP 6.0A CPU 候选生成静态合同与机器验收见 `contracts/PIJWM_STEP_06_0A_UNIFIED_CANDIDATE_GENERATION_CONTRACT_V1.md`、`implementation_records/STEP_06_0A_UNIFIED_CANDIDATE_GENERATION_CONTRACT_CPU.md`。5.6B 独立远端训练未接触；下文较早的“未正式训练/GPU”是历史快照。

> 这是项目的导航入口，不替代代码、配置、原始实验产物或机器可读验收文件。
> 生成于 2026-09-08，状态更新于 2026-09-23。STEP 5.5 Formal Dataset v1 已接受；原 H4 interface smoke 只读 runtime 1+1，STEP 5.5-PATCH 另行验证 full-shard 4416/1104 CPU 消费路径与 Return/lifecycle 审计。full/formal training、GPU execution、Planner 与 locked-test 仍关闭，旧训练与结果继续逻辑归档。

## 1. 进入项目的最短路径

ChatGPT 网页端先读 [`AI_CONTEXT/00_PROJECT_STATE.md`](../AI_CONTEXT/00_PROJECT_STATE.md)，再按 `01`–`08` 定位；Codex 开始工程任务时先读 `AGENTS.md`。完整顺序如下：

1. [`AGENTS.md`](../AGENTS.md)：永久治理规则、证据口径和安全边界。
2. [`AI_CONTEXT/00_PROJECT_STATE.md`](../AI_CONTEXT/00_PROJECT_STATE.md)：ChatGPT 当前快照和继续读取入口。
3. [`docs/PIJWM_IMPLEMENTATION_TRACKER.md`](PIJWM_IMPLEMENTATION_TRACKER.md)：新定义实施总表、复用分类和当前 Step。
4. [`docs/implementation_records/STEP_01_AUDIT.md`](implementation_records/STEP_01_AUDIT.md)：Step 1 定义—实现审计主记录。
5. [`docs/implementation_records/STEP_02_4_COMMUNICATION_OUTCOME_SEMANTICS.md`](implementation_records/STEP_02_4_COMMUNICATION_OUTCOME_SEMANTICS.md)：Raw 通信 Outcome 最终真实验收与冻结记录。
6. [`docs/implementation_records/STEP_04_1_PI_GRAPH_OBJECT_FIELD_RELATION_MAPPING.md`](implementation_records/STEP_04_1_PI_GRAPH_OBJECT_FIELD_RELATION_MAPPING.md)：当前对象—字段—关系 mapping、数据 gap 与旧实现冲突。
7. [`docs/contracts/PIJWM_DEFINITION_05_LOSS_TRAINING_EVALUATION_V1.md`](contracts/PIJWM_DEFINITION_05_LOSS_TRAINING_EVALUATION_V1.md)：Definition 05 最新冻结决策、评价口径和禁止项。
8. [`docs/implementation_records/STEP_05_0_DEFINITION_05_DECISION_FREEZE.md`](implementation_records/STEP_05_0_DEFINITION_05_DECISION_FREEZE.md)：STEP 5.0 定向审计、复用分类、缺口和证据边界。
9. [`docs/implementation_records/STEP_05_5_PATCH_FULL_CONSUMPTION_FIXED_SUPPORT_CLOSURE.md`](implementation_records/STEP_05_5_PATCH_FULL_CONSUMPTION_FIXED_SUPPORT_CLOSURE.md)：Formal Dataset full-shard CPU 消费、future Return 与 lifecycle repair 补丁证据。
10. [`AI_CONTEXT/04_MODULE_MAP.md`](../AI_CONTEXT/04_MODULE_MAP.md)：问题到真实源码的最短路由。
11. [`docs/COLLABORATION_GUIDE.md`](COLLABORATION_GUIDE.md)：用户与 AI 的职责、独立判断、解释和问答规则。
12. [`docs/RESTRUCTURE_ACCEPTANCE.md`](RESTRUCTURE_ACCEPTANCE.md)：重构目标、可观察验收和剩余安全限制。
13. [`task_plan.md`](../task_plan.md)：当前任务、停止门和唯一下一动作。
13. [`记录/文件树与证据分层_20260826.md`](../记录/文件树与证据分层_20260826.md)：文件职责和证据等级。
14. [`记录/本地计划表.md`](../记录/本地计划表.md)：项目粗粒度路线和阶段边界。
15. [`记录/PIJWM主文档.md`](../记录/PIJWM主文档.md)：理论、数据、方法和评价定义。
16. [`记录/8.12之后推进.md`](../记录/8.12之后推进.md)：最新推进、失败和阻塞。
17. [`docs/RESEARCH_STATUS.md`](RESEARCH_STATUS.md)：面向人和 AI 的当前研究状态摘要。
18. [`docs/CODE_INDEX.md`](CODE_INDEX.md) 与 [`docs/RETRIEVAL_GUIDE.md`](RETRIEVAL_GUIDE.md)：代码状态和固定检索路线。
19. [`docs/registries/`](registries/)：文件、依赖、实验、结果、历史方法、问题路由、文档权威和延后任务的机器入口。
20. `code/artifacts/` 中与问题直接对应的 manifest、audit、runtime 和原始结果：最终判断必须回到这里核实。

根目录 `PROJECT_CONTEXT.md` 是最近一次交接快照；它用于补充上下文，但如果与更新的过程记录或机器产物冲突，以更新证据为准。

## 2. 当前状态卡片

- 项目：PI-JWM（Physical-Information Joint World Model）。
- AirFogSim：只作为仿真器和数据生成工具，不是 PI-JWM 框架主体。
- 当前路线：研究者最新 `00–06` 目标定义 → 经授权的 Implementation Step。
- 当前 Step：STEP 5.2 COMPLETE / FROZEN FOR CPU DEVELOPMENT TRAINING-LOOP INTEGRATION；STEP 5.3 尚未执行。
- 新定义实现：typed graph、aligned `Z_t^{PI,L_g}` encoder、Structured RSSM prior rollout、5.1B loss/posterior/KL/metric primitives 与 5.2 CPU training loop 已实现。现有旧 `entity_aligned_dual_graph_rssm_v1`、P4/P6、两个 seed 和 checkpoint 仍是 Historical / Archived evidence。
- 当前主要缺口：STEP 5.2 只有少量 CPU optimizer smoke，尚无 tiny-data overfit、full training、性能或校准结果；正式候选生成和真实反馈重规划仍未实现。Route/Comp non-empty development coverage=0；真实 Return multi-hop 与 same-destination partial-hop reroute 仍缺更强 runtime evidence；formal capacities 未冻结。
- `locked_test`：继续封存；`formal_performance_claim_ready=false`。

## 3. 顶层目录地图

| 路径 | 主要职责 | 使用口径 |
| --- | --- | --- |
| `code/src/pi_jwm/` | 可复用 PI-JWM 实现 | 说明代码实际实现了什么，不能单独证明方法已验收 |
| `code/scripts/` | 数据构建、训练、审计、评估入口 | 脚本启动成功不等于实验通过 |
| `code/tests/` | 单元、契约、机制、回归测试 | 只证明测试覆盖的断言 |
| `code/reference/AirFogSim/` | 第三方仿真器 | 只作为数据源/执行环境，不改作框架主体 |
| `code/artifacts/` | 数据、tensor、checkpoint、报告、哈希和机器证据 | 读取 manifest、状态和来源后才能作结论 |
| `记录/` | 理论、计划、进展、交接、迁移证据 | 权威记录与过程/历史记录分开读取 |
| `literature/` | 本地权威文献库 | 文献事实来源，不等于项目实现证据 |
| `meeting/` | 组会材料和汇报资料 | 面向老师的解释材料，不能单独证明实现 |
| `paper/` | 正式论文和论文归档 | 方法冻结后使用，草稿不替代实验证据 |
| `docs/` | 导航、架构、状态、索引、模板和杂项 | 帮助检索，不替代原始证据 |
| `AI_CONTEXT/` | ChatGPT 网页端的精简状态、架构、数据、模块、实验、决策和问题入口 | 快速恢复上下文，不替代源码/config/experiment |

## 4. 当前代码入口

| 研究环节 | 主要入口 | 作用 |
| --- | --- | --- |
| 信息边合同 | `code/src/pi_jwm/information_edge_contract_v4.py` | 定义可审计的信息流字段和缺失语义 |
| 双图采集合同 | `code/src/pi_jwm/full_dual_graph_collector_contract_v1.py` | 分离决策、执行和结果，检查动作合法性 |
| 新 PI graph mapping | `code/src/pi_jwm/step4_1_pi_graph_mapping_v1.py` | 当前数据到严格 Physical/Information 语义、gap 与 forbidden placement；不构图 |
| 正式窗口数据 | `code/src/pi_jwm/formal_airfogsim_window_v1.py` | 读取正式 split、窗口、mask 和静态映射 |
| 正式图编码 | `code/src/pi_jwm/formal_dual_graph_world_model_v1.py` | 物理图、信息图、任务图和跨图消息传播 |
| 确定性规则层 | `code/src/pi_jwm/formal_deterministic_rule_layer_v1.py` | 更新容量、交付量、工作量、生命周期和 DAG 状态 |
| 实体级 RSSM | `code/src/pi_jwm/formal_entity_aligned_rssm_world_model_v1.py` | 节点、物理边、数据流、任务的实体级 prior/posterior |
| 当前 Structured RSSM | `code/src/pi_jwm/step4_4_structured_rssm_world_model_v1.py` | 五类 aligned h、Vehicle/Comm z、Action routing、known stochastic outage、rule feedback 与 dynamic graph rollout；未训练 |
| 损失与指标 | `code/src/pi_jwm/formal_world_model_loss_v1.py`、`formal_world_model_metrics_v1.py` | 训练目标、状态预测和系统指标 |
| P4 门控 | `code/src/pi_jwm/formal_p4_gate_v1.py` | 计算正式单 seed 数值门 |
| 正式 GPU seed 入口 | `code/scripts/run_formal_p4_entity_rssm_gpu_v1.py` | 校验 seed、冻结前提、输出目录和 `locked_test` 边界后调用底层训练器 |
| 底层 GPU 训练器 | `code/scripts/run_formal_dual_graph_gpu_train_v1.py` | 两阶段 base/RSSM 训练和 checkpoint 选择 |
| 项目知识检索 | `code/scripts/query_project_knowledge_v1.py` | 只读查询当前方法、实验、结果、历史方案和延期任务 |
| 规划器原型 | `code/src/pi_jwm/formal_candidate_rollout_planner_v1.py` | 逐候选 world-model rollout 机制原型，尚未开放 P6 |

## 5. 当前证据链

```text
AirFogSim 场景/轨迹
        ↓
严格采集合同：决策 → 执行 → 结果
        ↓
正式 tensor：过去 8 步 + 未来 20 步动作/目标
        ↓
物理图 + 信息图 + 任务图 + 跨图附着/承载关系
        ↓
确定性双图 base
        ↓ 冻结 base
实体级 RSSM prior/posterior
        ↓
checkpoint / 原始 metrics / manifest / 独立验收
        ↓
跨 seed P4 审计
        ↓（尚未开放）
P6 逐候选推演、选首动作、执行后滚动重规划
```

## 6. 历史代码如何定位

- `formal_*`：当前 P4 及正式合同相关实现，但仍需以最新 artifact 判断状态。
- `airfogsim_*`、`full_dual_graph_*`、`information_edge_*`：数据、采集器和双图合同演进。
- `r3_*` 至 `r6_*`：历史阶段实验和策略路径；不能覆盖当前 P4 边界。
- `v6_*` 至 `v11_*`：更早的世界模型、selector 和决策诊断；主要用于追溯失败原因。
- `code/artifacts/audit/`、`experiments/`、`tmp/`：按 evidence guide 读取，不能按 `final`、`best` 或 `latest` 文件名提升证据等级。

## 7. 常见问题的检索路线

| 问题 | 先看 | 再核实 |
| --- | --- | --- |
| 当前用了什么方法 | `RESEARCH_STATUS.md` | 当前模型、冻结协议、run manifest |
| 某个模块在哪里 | 本页入口表 | `code/src/pi_jwm/` 和对应测试 |
| 某个数字从哪里来 | `RESULTS_INDEX.md` | 原始 metrics、checkpoint、manifest、audit |
| 实验做过没有 | `EXPERIMENT_INDEX.md` | 具体实验目录和 run summary |
| 旧方法为什么弃用 | `registries/historical_method_registry.json` | 对应历史实验、失败门和诊断 artifact |
| 能不能进入 P6 | `RESEARCH_STATUS.md` | 最新 P4 gate 和计划记录 |
| 某文件是否当前正式代码 | `CODE_INDEX.md` | `registries/generated/python_dependency_map.json` |
| 第三个 seed 如何续接 | `registries/deferred_work.json` | 冻结协议和两枚 acceptance JSON |
| 文档或历史状态冲突 | `KNOWN_CONFLICTS.md` | `registries/document_authority.json` 和原始证据 |

索引只负责导航。任何影响科研结论的回答，必须回到代码、配置、原始结果和机器可读证据验证。
- Step 3.1F finalized model-ready History and its bounded index/provenance patch: `docs/contracts/PIJWM_MODEL_READY_SAMPLE_TENSOR_CONTRACT_V1.md`, `docs/implementation_records/STEP_03_1F_MODEL_READY_HISTORY_CONTRACT_FINALIZATION.md`, sample artifact and Git-tracked observation-only future-reference audit under `code/artifacts/protocols/pi_jwm_model_ready_sample_v1_20260919/`.

常见问题可以先运行 `$env:PYTHONUTF8='1'; python code/scripts/query_project_knowledge_v1.py --query "问题"`。该入口只读注册表并给出候选路径，不访问 `locked_test`，也不会自动执行实验。

## 8. 训练与同步保护

以下位置在训练或同步期间禁止移动、重命名、删除、覆盖和批量整理：

- `code/artifacts/experiments/`；
- `code/artifacts/formal_tensor/`、`formal_data/`、`protocol/`、`protocols/`；
- 当前 live evidence、staging、checkpoint、predictions、runtime、manifest；
- 远端同步产生的传输目录；
- 任何正在被 Python/GPU 进程写入的文件。

第一阶段只新增导航文件。当前训练虽然已经结束，但后续如果需要归档或移动，仍必须先确认同步静止，并准备逐文件路径映射、哈希和回滚方案。
## Current Planner objective PATCH (2026-09-28)

STEP 6.2A-PATCH reconciles the current 4.2C Flow Ledger and adds a Planner-only causal side-state. STEP 6.2B remains BLOCKED by the 4.2C-C/4.4 route-index mismatch. Start with `docs/implementation_records/STEP_06_2A_PATCH_PLANNER_OBJECTIVE_READINESS_RECONCILIATION.md`, then `code/artifacts/protocols/pi_jwm_step6_2a_patch_objective_readiness_v1_20260928/12_step6_2b_readiness_recomputed.json`.
2026-09-30 STEP 6.3D 3080 Ti 迁移与执行资格：入口为 `docs/implementation_records/STEP_06_3D_3080TI_MIGRATION_QUALIFICATION.md`；机器证据在 `code/artifacts/protocols/pi_jwm_step6_3d_3080ti_migration_v1_20260930/`。正式调参/Validation 比较未运行。

## 文献索引（2026-11-01）

- 当前入口：[PIJWM Zotero完整索引](../doc/literature-notes/zotero-clean/2026-11-01/PIJWM_ZOTERO_DETAILED_INDEX_20261101.md)，121个唯一主条目。
- 分类、审批、重复和证据边界：[本次审计](../doc/literature-notes/zotero-clean/2026-11-01/CLEANUP_REPORT.md)。此索引不替代Zotero条目和原文。
