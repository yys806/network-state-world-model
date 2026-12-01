<!-- PIJWM R2-09A 2026-10-27 -->
## 2026-10-27 — R2-09A 边界与未决项

确定性 CPU 引擎的交付回执只表示 synthetic engineering service；不能外推 AirFogSim 真实无线、覆盖、物理同步或检测精度。`deadline_boundary` 与 `same_time_event_order` 已显式可配并分别测试，但未写入 formal pending 决策。R2-07 原生步内时序、SINR/中断、高度/快衰落和原生 Mbit—payload byte 绑定仍阻塞真实无线接入。真实编码时延、真实检测器、空间切块/重组和正式任务参数仍未实现。
<!-- END PIJWM R2-09A -->

<!-- PIJWM R2-08 2026-10-27 -->
## 2026-10-27 — R2-08 合同完成不解除真实阻塞

formal_pending完整性门拒绝运行；真实样本多节点映射/粒度/时延参数未决。R2-06真实时间/配准与R2-05A评价阻塞不变；R2-07原生步内错位、SINR域/中断/V2I高度/快衰落和原生Mbit—payload byte绑定未解决。生命周期NOT_RUN，索引五项失败不push。

合同：docs/contracts/PIJWM_SCENARIO_CONTRACT_V1.md；报告：docs/implementation_records/STEP_R2_08_SCENARIO_CONTRACT_INTERFACES.md；最终验收：code/artifacts/audit/pi_jwm_r2_08_scenario_contract_20261027/final_acceptance_v2/result.json。无数据集访问、GPU、训练或locked_test；只完成任务3合同，不自动开始任务4。
<!-- END PIJWM R2-08 -->

<!-- V2U4REAL R2-07 2026-10-27 -->
## 2026-10-27 — R2-07时刻与无线待决

原生实体标签滞后一帧；步内无线入口env=t但traffic/位置=t+0.1，外部步后观测只隔离误读。V2I三维范数再加默认高度，dB SINR进入比值中断公式且截负dB，快衰落取样本处PDF再log并跨RB广播；源码行为已核实，物理可信度未通过，未改vendor。自有RB掩码避免未激活正数计服务，但不修复上述传播问题。 原生trans_data数值为Mbit，payload字节长度尚未映射到原生task_size；该任务4单位合同仍BLOCKED。

记录：docs/implementation_records/STEP_R2_07_AIRFOGSIM_TRAJECTORY_CLOCK_RADIO_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_airfogsim_r2_07_20261027/result.json。只用合成CPU输入，无数据集读取、GPU、训练、非train访问、下载或vendor修改；任务3/4本轮NOT_RUN，不自动启动。
<!-- END V2U4REAL R2-07 -->

<!-- V2U4REAL R2-06 2026-10-27 -->
## 2026-10-27 — R2-06 RGB与正式数据阻塞

实际RGB缺失，格式/分辨率/解码/重复/曝光不可实测；相机外参方向、物理时钟和传感器绑定缺证据。UAV外参每个已选key不同，不能拿首帧作为全局标定。继承2组车辆重复PCD、NOT_ESTABLISHED物理对齐及R2-05A类别/BEV评价/B路径冲突；不修改数据或门限。

实施记录：docs/implementation_records/STEP_R2_06_V2U4REAL_RGB_LIDAR_MODALITY_AUDIT.md；机器证据：code/artifacts/audit/v2u4real_r2_06_20261027/result.json。仅train/CPU审计；GPU、训练、模型推理、validation/test/locked_test和新下载均未执行。
<!-- END V2U4REAL R2-06 -->

<!-- V2U4REAL R2-05B 2026-10-27 -->
## 2026-10-27 — R2-05B 边界与阻塞

- 真实 PCD/YAML、字段/有限性/SHA 和方案 B 来源追溯通过；坐标单位/轴向/物理对齐仍 `NOT_ESTABLISHED`。
- `MockPerception` 只为接口冒烟，不能当真实检测器或精度证据；未访问 GPU/`locked_test`。
- `airfogsim` conda 环境实际 CPU smoke PASS（应用任务队列和 `env.step`），但四类通信 `data_size` 保持0，真实无线交付仍 `BLOCKED_NOT_ATTEMPTED`。
- 基础环境缺 `traci`，`airfogsim` 环境缺 `scipy`；标签回执通过跨环境只读复用，未修改环境依赖。AirFogSim 原生 `task_lifecycle_state=finished` 与队列语义冲突，已用自有 waiting 状态隔离。
<!-- END V2U4REAL R2-05B -->

<!-- V2U4REAL R2-05A 2026-10-27 -->
## 2026-10-27 — STEP R2-05A 感知基线审计（草案待审）

新记录：论文3D AP与代码BEV IoU、论文Vehicle/Cyclist与原生Car-only、方案B与原生首次去重均有差异；AP默认非全局排分且原地改统计，零GT有除零缺口。正式训练阻塞；知识索引既存5项不同步未重建。

实施记录：docs/implementation_records/STEP_R2_05A_V2U4REAL_BASELINE_DATA_EVAL_AUDIT.md；草案：docs/contracts/PIJWM_PERCEPTION_BASELINE_DATA_EVAL_CONTRACT_DRAFT_V1.md；机器证据：code/artifacts/audit/v2u4real_r2_05a_20261027/result.json。未用GPU/locked_test/训练/推理服务；无正式标签写回。
<!-- END V2U4REAL R2-05A -->

<!-- V2U4REAL R2-04C 2026-10-27 -->
## 2026-10-27 — STEP R2-04C 官方标签合并规则冻结

方案B已由研究者明确选择并冻结：同ID冲突时UAV覆盖车辆，车辆独有和UAV独有对象保留。该规则是implementation-faithful policy，不声称与论文所有文字一致。五帧内存模拟通过，原始YAML未写回；不启动R2-05、GPU或locked_test。

R2-04C已解决标签来源优先级的研究者决策：采用官方实现的UAV覆盖；仍未解决字段语义、角度顺序、尺寸差异、物理标定和论文/代码完整一致性。

详见 [R2-04C实施记录](../docs/implementation_records/STEP_R2_04C_V2U4REAL_LABEL_MERGE_POLICY.md) 和正式合同 `docs/contracts/PIJWM_V2U4REAL_LABEL_MERGE_POLICY_V1.md`；机器结果 `code/artifacts/audit/v2u4real_r2_04c_20261027/result.json`。
<!-- END V2U4REAL R2-04C -->

<!-- V2U4REAL R2-04B 2026-10-26 -->
## 2026-10-26 — STEP R2-04B 五帧内部几何审计完成

R2-04B 固定五帧20文件身份/读取及官方变换数学检查5/5通过；8次同ID中心距离0.129–1.113代码单位，尺寸跨端存在稳定差异，仅支持有限内部一致性。真实物理对齐NOT_ESTABLISHED；无GPU/locked_test/回放/训练/ICP。

新冲突：论文§4.2同对象偏移时保留ego框；固定uav_to_single.py:193–199由UAV同ID覆盖。Status: Awaiting Researcher Decision。本轮不合并标签、不选择优先级；轴变换系数/应用阶段与标注角度合同仍缺证据。

详见 [R2-04B 实施记录](../docs/implementation_records/STEP_R2_04B_V2U4REAL_MULTI_FRAME_COORDINATE_CONSISTENCY.md)；实测以 `code/artifacts/audit/v2u4real_r2_04b_20261026/result.json` 为准。坐标合同已分层记录，但轴向/标定/物理时钟未独立核验；不自动开放R2-05。
<!-- END V2U4REAL R2-04B -->

<!-- V2U4REAL R2-04A 2026-10-26 -->
## 2026-10-26 — STEP R2-04A 单帧数学诊断完成，物理对齐未建立

固定 train 单帧 1752814590.2 的官方 list/list 相对变换及全点正逆/距离检查 PASS；标注仅 official_code_interpretation_only，真实物理对齐 NOT_ESTABLISHED。无 GPU、locked_test、回放或训练。

数学可逆不解决时间配对、实际单位/轴向、预定义轴变换及 RTK/GICP/人工修正来源，也不解决 angle/location/center 合同。

详见 [R2-04A 实施记录](../docs/implementation_records/STEP_R2_04A_V2U4REAL_SINGLE_FRAME_GEOMETRY.md)；原始证据 `code/artifacts/audit/v2u4real_r2_04a_20261026/result.json`。先前 R2-03 的“未执行真实变换”仅描述其历史时点；本轮新授权只完成有限诊断，没有解除 R2-04 物理验收阻塞。
<!-- END V2U4REAL R2-04A -->

<!-- V2U4REAL R2-03 2026-10-26 -->
## 2026-10-26 — V2U4Real 时间、坐标与重复观测阻塞

固定 16 键中没有逐帧物理时间，论文的 GPS/PTP/PPS、最近帧和 20 ms 是论文级声明，不是本地配对测量。官方读取器以文件 stem 关联，导出器另有排序后 `zip` 路径。`lidar_pose` 的参考点/单位与轴变换状态、标注角度顺序/`location+center`、跨端配准矩阵方向仍未确定；官方函数的文档和一条矩阵分支实现不一致。两组车辆 PCD 内容完全重复，原因未知。阻塞证据和 R2-04 准入条件见 [R2-03 实施记录](../docs/implementation_records/STEP_R2_03_V2U4REAL_DATA_CONTRACT_AUDIT.md)。
<!-- END V2U4REAL R2-03 -->

<!-- V2U4REAL R2-02 2026-10-26 -->
## 2026-10-26 — V2U4Real 完整真实样本准备（总体 BLOCKED）

R2-02 已解决 Ouster/YAML 文件获取和数值相机标定缺失；仍无原始采集时钟/单位/原点与逐端偏差、标定方向绑定。车辆 PCD 4590.7/.8、4590.9/4591.0 各组同 SHA，不能当独立同步采集证据。总状态 BLOCKED；不放宽读取器或猜时间。

详见 [R2-02 实施记录](../docs/implementation_records/STEP_R2_02_V2U4REAL_COMPLETE_SAMPLES.md)；结论以实际文件和机器审计为准。
<!-- END V2U4REAL R2-02 -->

<!-- V2U4REAL R2-01 2026-10-26 -->
## 2026-10-26 — 真实训练数据与官方资料准备

R2-01 仍缺至少 3 个连续共同 Ouster PCD/YAML 对、物理时间字段/单位/原点和样本数值标定；车辆首个 M1 PCD 有 NaN/Inf，不自动过滤。官方无逐帧索引，最小整场景两包约 1.16 GiB，未下载。R1 的混合矩阵分支进一步静态定位：真实调用传直接 LiDAR→ego 矩阵，仿真调用传 ego_pose 列表；通用文档差异不等于真实路径已证错或已验收。无线问题仍未修改。

详见 [R2-01 实施记录](../docs/implementation_records/STEP_R2_01_V2U4REAL_DATA_PREPARATION.md)；本条仅作导航，以原始文件、来源和审计为准。
<!-- END V2U4REAL R2-01 -->

<!-- V2U4REAL R1 2026-10-25 -->
## 2026-10-25 — 车—UAV 数据/仿真接口第一轮审计

本轮实证阻塞：无真实训练样本/物理时间/坐标标定；原生 real 模式漏新车辆、车辆 z 丢失，UAV setter 为速度积分，实体更新时间落后一帧；V2I 三维距离重复叠高度；中断概率使用 dB（历史已记录）；未分配 RB 伪速率；快衰落跨 RB 广播及 PDF 语义。官方 list+matrix 变换分支与文档约定不一致。详见实施记录；没有擅改模型或旧结果。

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

## 2026-10-10 STEP 6.4J — r29 日志 schema 与独立落盘验收闭环

已统一正式日志字段为 `search_attempt`，修复 SEARCH_INTENT 与全局 attempts 的字段错配。独立验收器从实际落盘 `pilot_attempt.json`、已启动 episode 的 `journal.jsonl`、`episode_receipt.json` 和 `decision_*.json` 重建结果；未启动 episode允许没有日志，已启动 episode缺失/损坏/重复/预算/WM transition计数不一致则 BLOCKED。新增独立 CLI `code/scripts/audit_step6_4j_formal_v1.py`，22项专项测试全部通过，覆盖两 episode 16 步 COMPLETED/0、首轮失败 BLOCKED/1、资格后资源停止 PARTIAL/2、fallback C PARTIAL/2、缺失/重复/损坏日志、预算不匹配和不完整无合法原因。r25真实 CPU AirFogSim证据保留并通过：2 episode、4 次真实 env.step。r29 execution_config_id=`f2b71e6b06b372a21c891a432680663259ef2f5108b0704eff844433b39f9bdc`。
## 2026-10-10 STEP 6.4J — 最终日志与独立验收闭环修复

r28 统一正式日志 schema：所有 SEARCH_INTENT、WM_TRANSITION_ATTEMPT、FINAL_DECISION、decision receipt 和全局 search_attempts 使用 `search_attempt`。`audit_formal_result()` 现在只从落盘的 `pilot_attempt.json`、已启动 episode 的 `journal.jsonl`、`episode_receipt.json` 和 `decision_*.json` 重建结果；未启动 episode可没有日志，已启动 episode缺日志/损坏/重复/预算或序列不一致则 BLOCKED。新增 CLI 独立审计 `code/scripts/audit_step6_4j_formal_v1.py`，13项落盘/退出码测试覆盖 COMPLETED、首轮资格失败、合法 PARTIAL、fallback C、缺失/重复/损坏日志、预算不匹配和未完成无停止原因。r25真实 AirFogSim CPU证据保留：2 episode、4次真实 env.step、独立工程审计 PASS。GPU、正式 Pilot、baseline、Hybrid、locked_test 未运行。
## 2026-10-10 STEP 6.4J — GPU Pilot 停止门修复与 r27 冻结

正式 GPU 分支采用全局一次性停止状态机，首个 B512 决策须完成 CUDA/FP32/batch16/执行身份、512 次独立 WM 转移、scorer 有限性、winner 或冻结 fallback A、真实 env.step 与 fresh observation 验收；失败立即 BLOCKED 且不启动第二 episode。每次真实 transition 调用前先同步 journal 与 attempted-search 记录，失败尝试计入 16 次总预算。600 秒单次规划使用硬中断，不返回 early-best；10200 秒资源门、预算溢出、重复动作/root、NaN/Inf 和异常均受停止门约束。最终结果从两条 episode 的决策 receipt、journal 与尝试记录独立重建：两条各 8 步为 COMPLETED/0；首个资格 PASS 后合法资源终止或协议允许的 fallback C 为 PARTIAL/2；资格/身份/预算/执行异常为 BLOCKED/1。r27 execution_config_id=`c019c075e35f10560f2a059ac8abf94809c8ef5d18b2f2be82585dec76ba3cf2`。r25 同核心真实 CPU 回归为 4 次 env.step、双 episode/fresh roots PASS；GPU、正式 Pilot、baseline、Hybrid、locked_test 未运行。
## 2026-10-10 STEP 6.4J — GPU Pilot 停止门修复与 r26 冻结

正式 GPU 分支已改为全局一次性停止状态机：首个 B512 CUDA 决策必须完成身份、FP32/batch16、512 次独立 WM 转移、有限 scorer、winner/fallback A、真实 env.step 和 fresh observation；任一失败立即 BLOCKED，第二条 episode 不启动。搜索尝试在 Planner 调用前落盘并计入预算；600 秒单次规划、10200 秒实例资源门、重复 receipt/root、NaN/Inf、反馈/History 不一致均失败停止。最终状态由原始 receipt、journal、attempted-search 和 env.step 记录独立重建：COMPLETED=两条各8步；PARTIAL=资格通过后合法资源停止或冻结 fallback C；BLOCKED=资格/身份/预算/执行异常。r26 protocol 已重新冻结，execution_config_id=`bba80a237795e1fd6e03a6c0047005ae182d60b1178c3468c4f235bc5aced922`。r25 同一生产核心 CPU 回归仍为两 episode、4 次真实 env.step、独立审计 PASS；GPU、正式 Pilot、baseline、Hybrid、locked_test 未运行。
<!-- STEP6.4J CURRENT -->
## 2026-10-10 STEP 6.4J 当前状态

当前最终冻结为 r23，execution_config_id=103bca16ef006869fe4da1af5f3402481c5a549ca6166bcd5e15ba9d6906fbfc。4 次真实 env.step、2 条 episode、每条 2 个 fresh root，History/真实 post-step outcome 独立审计 PASS；GPU、正式 Pilot、baseline、Hybrid、locked_test 未运行。协议部署 SHA verifier PASS，Git 同步后 READY_FOR_GPU_LAUNCH=true。

<!-- STEP6.4J CURRENT -->
## 2026-10-09 STEP 6.4J — S-CEM B512 最小真实 GPU Pilot 协议冻结

研究者已授权2条dev_validation源轨迹、每条最多8个决策、search seed6311，最多16次B512；前2轨迹按trajectory_id UTF8 SHA256排序，初始frame取该轨迹静态manifest最早frame，不依据搜索结果。CPU协议与manifest已冻结，Pilot执行身份见 `code/artifacts/protocols/pi_jwm_step6_4j_s_cem_gpu_pilot_v1_20261009/00_protocol.json`，execution_config_id=`31667b891be356017220e205e19a33b1e3aeaf7df8fcc8f11af147061303ddf8`。

配置：S-CEM K4/rho0.2、B512、H4、batch16、RTX3080Ti CUDA FP32、Route NOOP、fallback A一次失败即C、同步暂停仿真。CPU manifest/SHA/测试通过；GPU尚未启动。首个真实CUDA决策是资格门并计入16次，不额外搜索；单次>600秒或实例累计达到10200秒停止新规划，身份/源码/checkpoint/预算/scorer/NaN/重复任务异常立即停Pilot。locked_test=false，正式闭环性能仍NOT_STARTED。下一步是远端精确提交、硬件与依赖只读检查，通过后启动首个批准episode。
<!-- END STEP6.4J CURRENT -->

<!-- STEP6.4I CURRENT -->
## 2026-10-09 STEP 6.4I — Pure-search正式闭环CPU准备

STEP_6_4I=PASS（仅CPU正式闭环准备）；SEARCH_METHOD=S-CEM，K=4/rho=0.2；FINAL_CLOSED_LOOP_BUDGET=512，PLANNER_V1_CLOSED_LOOP_B_WM=512，H=4。研究者本轮明确接受6.4H所见Effort质量损失换取计算节约；B1024保留参考，不声称等价/最优，不冻结hybrid预算。Route=EXPLICIT_NOOP_ONLY；fallback=CURRENT_DOMAIN_A_ELSE_FAIL_CLOSED_C_V1（一次A失败即C，无重试）；同步暂停仿真、非实时。

独立CPU真实S-CEM机制：固定TRAIN anchor0003，engineering-only B64/batch1，两次winner第一步真实执行0.6→0.7→0.8s；每次实际64 unique transitions、13个不同可评分H4。第二root由新真实观测/History/后验重新构建，未复用预测root，模型与TRAIN normalization不变。固定TRAIN anchor0041注入NO_SCOREABLE_H4，canonical fallback A经同桥真实执行4.5→4.6s一次；不是搜索性能结论。74项focused CPU tests通过，覆盖空域、缺字段、bridge/setter/step异常、部分写入、重复决策保护、Return支持与Future Target poison。

CLOSED_LOOP_PRE_FORMAL_READINESS=READY_FOR_PROTOCOL_REVIEW；真实CPU链READY，r19双episode工程验收通过，live CUDA provider=IMPLEMENTED_NOT_GPU_VERIFIED。正式episode来源/数量/seed/长度、指标分母、timeout及baseline仍待研究者批准；GPU_LAUNCH_AUTHORIZED=false，READY_FOR_GPU_LAUNCH=true。FORMAL_CLOSED_LOOP_PERFORMANCE=NOT_STARTED；HYBRID_PLANNER=NOT_FROZEN；Stage B=NOT_STARTED/DEFERRED；GPU=NOT_USED；locked_test=false。

证据：docs/implementation_records/STEP_06_4I_PURE_SEARCH_CLOSED_LOOP_PREPARATION.md；docs/contracts/PIJWM_STEP_06_4I_FORMAL_CLOSED_LOOP_PROTOCOL_DRAFT_V1.md；code/artifacts/protocols/pi_jwm_step6_4i_closed_loop_readiness_v1_20261009_r2/15_acceptance.json。唯一下一动作：研究者审阅Protocol Draft，批准最小GPU pilot与首个live CUDA资格检查。本轮停止。以下较早内容均为历史时点，旧pending不覆盖本轮明确接受预算决定。

仍保留future Return-birth fixed-support、RouteNOOP、live slot上界及Effort质量损失。CUDA live组合尚未资格验证。real metrics为初始因果cohort草案，原生数据单位尚不能称物理bytes。第一次默认Python缺osmnx发生在创建环境/搜索之前，失败namespace保留；新r2使用airfogsim环境。fallback原birth诊断14错误，原09与旧源码保留、10独立修正为2，无动作重试。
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

6.4E stale-Flow动作/bridge不一致由6.4F修复并真实复验PASS。新独立issue：FORMAL_SEARCH_EVIDENCE_REUSE=TARGETED_REQUALIFICATION_REQUIRED，B512_EVIDENCE_REQUALIFICATION_REQUIRED=true；57/64旧winner/ranking无trace证据，7有全未来域充分证书。工作budget512仍保留。Final fallback待决定；behavior B无独立provider；setter非原子风险停止；Return-birth限制不改。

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

本Step无剩余阻塞。范围限制仍在：future Return-birth fixed support；真实winner Comm为空，非空Comm未在真实这次env.step覆盖；一个fixture和B64不证明所有状态可执行或在线预算合适。原生setter只写三个decision buffer；单线程暂停窗口内完整预验证、失败恢复并终止，无env.step/general-world rollback或异步原子性声明。最终fallback/hybrid/闭环性能仍待授权。

记录：`docs/implementation_records/STEP_06_4B_MINIMAL_CLOSED_LOOP_TWO_CYCLE_SMOKE.md`；独立验收：`code/artifacts/protocols/pi_jwm_step6_4b_two_cycle_smoke_v1_20261003/13_final_acceptance.json`；合同：`docs/contracts/PIJWM_STEP_06_4B_LIVE_CLOSED_LOOP_SMOKE_V1.md`。以下为历史记录，其中“当前”仅表示记录时点。

---

## 2026-10-03 STEP 6.4A 闭环前就绪审计（当前）

STEP 6.4A审计完成（审计证据PASS），CLOSED_LOOP_READINESS=BLOCKED。SEARCH_METHOD=MH-CEM仍只为pure-search backbone，非最终hybrid。局部链路7 IMPLEMENTED/3 PARTIAL/5 MISSING；缺live history-only输入/belief/sidecar、winner动作序列/首动作及真实ID执行桥、研究者fallback和latency决定、两轮真实反馈MH证据。MH B1024搜索median90.506/P90 204.916/P95 284.152/max421.701秒；仿真slot0.1秒不是墙钟deadline，DECISION_LATENCY_REQUIREMENT=UNRESOLVED，尚无在线执行证据。Stage B用途由研究者冻结为online-budget trade-off，不能重选算法；A约30.46–41.85h、B NEW PROPOSAL约10.26–14.06h、C NEW PROPOSAL约1.54–2.11h，仅成本情景。4090_MIGRATION_NOT_YET_JUSTIFIED。Stage B=NOT_STARTED，GPU=NOT_USED，locked_test=false。唯一下一动作研究者确定fallback及decision latency模式，再授权最小接口集成；不自动运行实验。

新阻塞见06 receipt。fallback候选均不通用于所有状态，尤其eligible compute不可全NOOP。32/64困难锚点和future Return-birth限制仍保留。warm start/learned proposal不要求首个pure-search smoke实现，但不得宣称已实现。

记录：`docs/implementation_records/STEP_06_4A_CLOSED_LOOP_READINESS_STAGE_B_PURPOSE_FREEZE.md`；机器审计：`code/artifacts/protocols/pi_jwm_step6_4a_readiness_v1_20261003/06_go_no_go_receipt.json`。下方为历史状态，不能用Stage A PASS替代闭环readiness。

---

## 2026-10-03 STEP 6.3D Stage A 最终验收（当前）

STEP_6_3D_VALIDATION_STAGE_A=PASS：960/960 原始结果完成并独立验身份、选法、配对统计及 SHA 归档；名义/实际一步转移均983,040。冻结规则选择 SEARCH_METHOD=MH-CEM，仅表示 Planner v1 structured-search backbone / pure-search baseline，不是最终 hybrid PI-JWM planner 冻结。三方法各160/320可评分H4（50%）；MH 对 S 为78胜/198平/44负，anchor-cluster 95% CI=[0.03125,0.184375]。正式运行40.6074小时、23.6410 cases/hour；GPU RTX3080Ti/CUDA/FP32/batch16 已硬停止。Stage B=NOT_STARTED，locked_test=false。future Return-birth 固定支持限制保留；无未解决执行阻塞。唯一下一动作是研究者审阅本次结果，禁止自动扩展实验。

限制：32/64锚点所有方法/5 seeds都没有可评分H4；future Return-birth unsupported计169349次，Grammar死路107488条；scorer exception/inconsistency=0，空cohort/static-empty=0。保留困难锚点，不降至H3、不改支持域。完整尝试与不同候选统计单位不同，不可强求加和。UTC间隔146183.063963秒与单调时钟146186.68076954922秒相差3.61681秒，原因Unverified，分别保留，未影响离散结果/选法。一次备份连接中断已恢复，无runner重启。

实施记录：`docs/implementation_records/STEP_06_3D_FORMAL_VALIDATION_STAGE_A.md`；独立验收：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/13_stage_a_acceptance_receipt.json`；归档 SHA：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/14_stage_a_archive_sha_manifest.json`。本机 D: 保留960 raw和ZIP，远端原始结果保留；Git仅保存小型证据。

---

以下均为历史记录；RUNNING / NOT_SELECTED 等较早状态不代表当前验收状态。

## 2026-10-01 STEP 6.3D FORMAL VALIDATION STAGE A（当前运行）

研究者已单独授权并启动 Formal Validation Stage A（仅 B1024）：64锚点×5 seeds×3方法=960 cases，名义预算983,040。2026-10-01北京时间19:26在RTX3080Ti/CUDA/FP32/batch16启动，启动前源码/768 TRAIN/771文件SHA/64锚点/checkpoint/执行身份全部PASS，Validation起点0。首批2个case已通过身份检查并持久备份；这是运行快照，不是最终效果结论。STEP_6_3D_VALIDATION_STAGE_A=RUNNING，VALIDATION_COMPARISON=RUNNING，SEARCH_METHOD=NOT_SELECTED，Stage B=NOT_STARTED，locked_test=false；future Return-birth限制保留。唯一下一动作是监控并备份Stage A，960完成后独立验收并停止。选择范围仅Planner v1 structured-search backbone/pure-search baseline，不是最终hybrid planner冻结。

记录：`docs/implementation_records/STEP_06_3D_FORMAL_VALIDATION_STAGE_A.md`；启动前机器收据：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/01_launch_preflight_receipt.json`；动态监控与本地备份在该运行目录。下方均为较早阶段快照，关于未授权/Validation0的表述不能代表当前运行。

## 2026-10-01 STEP 6.3D PRE-VALIDATION BLOCKER CLOSURE（当前）

PRE_VALIDATION_BLOCKER_CLOSURE=PASS，PRE_VALIDATION_AUDIT=PASS，VALIDATION_GO。研究者已明确CEM更新门统计当前轮实际完成的不同可评分四步候选；历史重采样可计入，retained-only不计入，原solver无改动。runner已分primary/diagnostic，1024完成后硬停止，256/512另行授权；六类配对统计及Return/scorer诊断完整。旧TRAIN 768 raw/log/05/06及原执行身份保持，TRAIN_REUSE_VALID=true、TRAIN_RERUN_REQUIRED=false，两种CEM仍(4,0.1)。新3080Ti Validation身份单独冻结。VALIDATION_RESULT_COUNT=0，VALIDATION_COMPARISON=NOT_STARTED，SEARCH_METHOD=NOT_SELECTED，locked_test=false；future Return-birth限制保留。唯一下一动作是研究者审阅并单独授权Stage A；本次不启动GPU或Validation。

入口：`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_BLOCKER_CLOSURE.md`；机器验收：`code/artifacts/protocols/pi_jwm_step6_3d_pre_validation_blocker_closure_v1_20261001/08_final_pre_validation_acceptance.json`。下方为较早快照，原B1/B2阻塞已关闭。

## 2026-10-01 STEP 6.3D PRE-VALIDATION AUDIT（当前）

STEP 6.3D Validation 前审计完成：PRE_VALIDATION_AUDIT=BLOCKED、VALIDATION_NO_GO。数学、预算/缓存、batch16四步可完成性、随机/顺序独立性及统计 oracle 通过；CEM 旧候选重放触发更新的“newly”定义待研究者确认，runner 缺六类配对/Return/scorer 汇总与 Stage A 停止门。TRAIN MH-vs-S=26胜/58平/12负，仅诊断。TRAIN closure PASS 和两种 (4,0.1) 配置保留；Validation=0、SEARCH_METHOD=NOT_SELECTED、locked_test=false，future Return birth 限制不变。唯一下一动作是明确语义并授权必要修补后再审计；本次不启动 GPU/Validation。

记录：`docs/implementation_records/STEP_06_3D_PRE_VALIDATION_SCIENTIFIC_IMPLEMENTATION_AUDIT.md`；机器验收：`code/artifacts/protocols/pi_jwm_step6_3d_pre_validation_audit_v1_20261001/09_pre_validation_audit_receipt.json`。下方均为较早记录。

# 已知问题与冲突

## 2026-10-01 STEP 6.3D TRAIN 后仍存在的边界

正式 TRAIN 八组配置均仅 48/96 cases 有可评分 H4。16/32 锚点、48/96 锚点/种子组合在所有配置中都未找到可评分路径；57,797 次不可评分 H4 完成尝试均记录 future Return birth 支持边界事件。另有 37,940 次 Grammar dead end；scorer 异常为零。重复配置/种子的边界计数不能当独立 Task birth。静态零 cohort 和空域残余为零。保持 `SUPPORTED_WITH_MODEL_OBJECTIVE_SUPPORT_LIMITATION`，不放宽 H4、删除困难锚点或推断两种方法相等。Validation 比较和方法选定尚未开始；正式 TRAIN wall-clock 21.38 小时，后续 Validation 的 93.54 小时仅为按 TRAIN 速度做的粗略资源估算。

## 2026-09-30 STEP 6.3D-PREFLIGHT-PATCH 后待决问题

静态零 cohort 输入已从正式清单中清除，但 TRAIN-only 固定 HRS/B64 的 H4 支持诊断恰好 16/32 锚点可评分、16/32 无可评分候选；27/32 锚点至少一条完整轨迹触发 future Return birth 边界。研究者未定义“大量不可评分”的比例阈值，所以 `H4_SEARCH_COMPARISON_READINESS=SUPPORTED_WITH_MODEL_OBJECTIVE_SUPPORT_LIMITATION`，正式 6.3D 可以继续；H4 scoreable success rate 单独报告。CPU batch 8 探针只带来约 1.11 倍于 batch 1 的吞吐，长期 CPU 资源仍是限制。没有据此放宽 H_sup、删除 Return 要求、改变评分器、增加搜索预算或筛除难样本。

## 2026-09-29 STEP 6.3D 执行资源与评分支持

完整冻结比较若预算均耗尽，需要 2,113,536 次独特候选一步 World Model 转移；本机只有 CPU，探针按单进程外推为数周量级。当前只证实一个 TRAIN 锚点的多条完整 H4 轨迹仍受既有 6.2B `H_sup` 支持边界限制，不能按完整 H4 评分。不得将此推广为整体成功率，也不得对其使用 H1–H3 backoff。TRAIN tuning、Validation paired comparison、cluster bootstrap 和正式方法选择尚未完成；不能标记 `STEP_6_3D=PASS`。

## 2026-09-29 STEP 6.3B/6.3C-PATCH 剩余边界

原全 eligible Task 覆盖规则与部分选择的冲突已由研究者正式决定解决。TRAIN 4416 H1 投影中，728 条依赖同决策 offload Route 的历史 Comm 行排除，任务数量条件拒绝为 0；1 个投影后未见通信结构、349 个 Comp alpha 不符、15 个正请求但 CPU base 为零、6 个未见联合结构仍拒绝，不因追求 100% 重放而放宽。TRAIN/Validation 静态空域为 14/4416、6/1104；结构准入 4045/4416 中，逐字段语义重放 3920 通过，125 个 Comp amount 差异超过既定绝对容差 `1e-7`（最大 `2.9793e-7`），未调整容差。没有 GPU、训练或 `locked_test`。

## 2026-09-29 STEP 6.3C

Static TRAIN feasibility shows 1935/4416 anchors with no formal candidate under the frozen joint-support and causal Comp rules. This is recorded evidence, not a license to widen support. The audit does not provide dynamic H2-H4 feasibility rates; `H_sup` remains a post-rollout scorer result. Candidate cardinalities can exceed 300 million, so full materialization is prohibited. Future optimizer work must preserve the shared domain, interleaved rebinding and `B_WM` contract.

## 2026-09-29 STEP 6.3B support boundaries

旧 6.3A 文档的 policy “no-op” 标签不能解释为空 action：TRAIN 中 Comm/Comp/Mob 分别有 674/913/2761 个该标签但 action 非空的 raw slots。6.0A 旧版同 Task 多 Comm row 拒绝与 TRAIN 293/4608 raw slots 冲突，现已修正。TRAIN-only future-Return `H_sup` 分布尚未统计；候选语法不依赖该直方图，实际 `H_sup` 仍需 rollout/scorer。4.4 预测状态不会在 Flow 完成时自动把 Task lifecycle 从 offloading 提升为 computing；未来 Comp 准入只用显式 predicted computing/唯一 Exec 关系，未证实的转变不能猜测。时间上未见的结构序列仅作标签且允许，泛化效果未验证。

## 2026-09-28 STEP 6.3A

Formal TRAIN Comp base is reproducible from current computing-task CPU work,
static node capacity and slot duration using the existing deterministic inner
CPU rule; observed global alpha is `{0.5,0.75,1.0}`. Independent Comm/Comp/Mob
factorization is `NOT_SUPPORTED` because observed joint and temporal structure
is sparse. Candidate syntax, support tiers and any optimizer remain unselected;
the recommendation is not a researcher decision.

## 2026-09-28 STEP 6.2B-PATCH 当前边界

先前的 pending Route `flow_index=-1` 与 existing same-path Route 改 Task-Agent Host/learned latent 是真实实现观察；研究者现以 Planner v1 Route 显式 no-op 策略把二者排除出正式候选域，故不再阻塞 `STEP_6_2B=PASS`。4.4 Route→Host 语义及真正 Route/offload/multi-hop Planner 留待未来单独研究；4.4 本 Patch 未改。Formal multi-hop learned coverage 仍为零，单 anchor CPU scorer 验收不等于候选排序质量或闭环性能。

## 2026-09-28 STEP 6.2B Objective acceptance blocker（历史）

`BLOCKED_ON_OBJECTIVE_SEMANTICS`：单跳 domain gate 实际允许 pending/no-current-Flow Route；正式 adapter 将它映射为 `pending_flow / flow_index=-1`，4.4 不创建 Flow，而 frozen Objective 只规定未来 Return birth 的 `H_sup`。scorer 现拒绝静默给此类 trace 正式评分，待研究者决定支持范围。另，同路径 existing-Flow Route 的 4.4 规则会在 hop 完成前修改 Task-Agent Host，尽管 holder/Flow 路线未变；需核对 Route/Host 因果语义。Comm effort 原分母把 242 条关系行当 RB support，已修为选定 anchor 的 50 个全局有效 RB ID；旧机器观测仍保留。scorer 的 fixed-support CPU 机制通过不等于 6.2B 完整验收。

## 2026-09-28 Route recovery closure

- Route deterministic mismatch：`RESOLVED_IN_CODE`，包括 intermediate-hop advancement 与 same-destination full-path reroute；证据见 ROUTE-RECOVERY receipts。
- `FORMAL_MULTIHOP_COVERAGE_MISSING`：train 4416 / validation 1104 windows 的 route width > 1 与 active multi-hop 均为 0。它是 coverage/generalization limitation，不是当前 checkpoint corruption evidence。
- Planner v1 明确排除 multi-hop，当前 readiness 只到 single-hop scorer implementation；patched full validation 未执行。

## STEP 6.1 之后的证据限制

四族机制验收只覆盖同一 Formal Validation anchor 和一个训练 seed；H1–H4 有响应不等于反事实预测准确、长时可靠、可用规划目标、候选生成覆盖或闭环收益。6.0C 的静态 CPU 预算不证明动态可用 CPU；UAV 空间/禁飞约束与 fallback 安全性未验证。配对随机诊断共用单个 generator，latent sampling 与无线 outage draw stream 未严格拆开。期望服务模式的 `outage_uniform_draw=NaN` 是未抽样哨兵值，有限性只针对实际 service 输出。

## STEP 5.6C 验收后的证据边界（2026-09-28）

- 正式训练已完成且 best checkpoint 冻结；此前“仍在运行/未核实”的段落是历史快照。当前只有一个 seed、12 条 validation trajectory 的观测；没有 baseline、locked-test、跨 seed 稳定性或闭环系统评价。`L_Val` 的下降不直接证明最终任务完成率、时延或 Planner 收益。Motion raw aggregate 混合不同物理量单位，不能标成单一米数。
- `best.pt` 和 `latest.pt` 均为 step 5520，模型张量逐项相同，但两个序列化文件 SHA 不同；冻结身份以 tracked final checkpoint manifest 中的 `best.pt` SHA 和本地 checkpoint 字节共同建立。CPU replay 只把冻结 CUDA 配置的运行设备映射到 CPU，未修改研究者配置或进行训练。
- STEP 6.0A–C 的静态 Planner 候选/动作域合同存在；本 Step 的 `planner=false` 指本训练 run/验收无模型候选 rollout、闭环执行或效果声明，不否定这些先前 CPU 合同。

## STEP 6.0C 之后仍未解决

6.0C 将 Comp/Mobility 的**Planner v1 操作域**冻结，不会把 6.0B 的 simulator `dynamic_available_cpu=unavailable` 或 UAV hard bounds absent 改写成已解决。缺 UAV 当前 heading/elevation 时域结果仍 UNKNOWN、不可编译；无当前静态 CPU 容量的正 Comp 请求为 VIOLATED。空间工作区、禁飞区、未来可行性与 fallback 安全性未验证。多 UAV 不同 profile 只是每架边际数据支持，非正式数据中精确联合采集模式。本地 AirFogSim 精确 Git 身份仍未取得。

## STEP 6.0B（2026-09-26）

- AirFogSim 本地源码目录无独立 `.git`；`git -C` 返回 PI-JWM 主仓库。相关文件 SHA-256 可核验，AirFogSim Git commit/branch/clean 状态不可声称。
- `dynamic_available_cpu`：静态容量可观察，但 simulator callback 没有原生总量约束/决策时刻可用量；维持 UNKNOWN。
- `mobility_numeric_bounds`：直接 setter/step 无硬数值检查；场景配置与行为数据均不能当 Planner hard bound，维持 UNKNOWN。
- Simulator raw UAV acceleration 是 `(old-new)/dt`，PI-JWM canonical/World Model 是 `(new-old)/dt`；Raw 已显式分离，不能混用。示例配置速度注释“每时隙距离”与执行公式乘以秒不一致，以执行源码为单位依据。

## STEP 6.0A（2026-09-26）

当前可可靠验证的是静态对象支持和动作张量结构；dynamic available CPU 没有已证实因果源，数值 UAV 控制边界未冻结，UNKNOWN 约束不得静默当成满足。未来专属 Return Flow birth 被 fixed-support 阻止。L>1 编译需要外部逐步因果状态，本 Step 不生成这些状态。合成四动作 fixture 不是现实 Planner 候选覆盖；无 fallback safety 或性能证据。

## STEP 5.6B 训练中证据边界（2026-09-25）

- 正式训练已启动并仍在运行；当前只有 step 1104、2208 两次完整 validation。中途图是过程诊断，不是训练完成、最终性能或泛化结论。训练 loss 的 Stage/Horizon 在 552/1104/2208 步变化，跨边界不可直接比较。Motion raw aggregate 混合不同单位；CSI raw error 使用 dB。图和原始日志 hash 见 `docs/figures/step5_6b_live_progress_20260925/`。locked_test、baseline、Planner 均未执行。

## STEP 5.6A-CONFIG-FREEZE 当时边界（2026-09-24，历史）

- GPU H4 few-step smoke 与完整 1104-window prior-only validation 均通过；这验证运行路径，不验证正式训练或预测性能。CUDA checkpoint 重载参数/状态完全一致；两次预测存在微小浮点差异（Motion 最大约 8.20e-8、CSI 最大约 7.63e-6），按记录的 `rtol=atol=1e-6` 均通过，不能声称逐位相同。
- （冻结前历史记录）正式训练数值配置曾待研究者决定；该状态已由下方 STEP 5.6A-CONFIG-FREEZE 记录取代。当前正式配置以 tracked freeze artifact 为准。
- 旧 STEP 5.5-SHARE README 所列代码版本只实证了 package/index 的 portable 解压加载；本次真实 H4 远端消费暴露并修复了模型状态构造对本地 Raw 的依赖。已有分享 ZIP 的 Dataset 字节和身份不变；完整 Trainer 使用应采用 STEP 5.6A 修复后的源码。
- Few-step smoke/未训练模型 validation 不是正式训练结果或性能证据。`formal_training=false`、`locked_test_accessed=false`、`baseline=false`、`planner=false`、`performance_claim=false`。
- Formal Training Config v1 已由研究者批准并冻结：`FORMAL_TRAINING_CONFIG=FROZEN`、`FORMAL_TRAINING_READINESS=READY_TO_START`。配置凭证位于 `code/artifacts/manifests/pi_jwm_step5_6a_formal_config_v1_20260924/`；这不表示已经启动 formal training。
- 原 GPU validation receipt 的 `available_sample_count=0` 是批内布尔字段在 merge 二次聚合时丢失的 bookkeeping 问题，不是有效目标不存在。CPU 从真实 validation target shards 重算为 `[1104,1104,1104,1104]`，numerator/count 与 `L_Val` 不变；原 receipt 保留，纠正凭证标记 `bookkeeping_only=true`、`no_gpu_rerun=true`。

## STEP 5.5-PATCH 修正的证据边界

- STEP 5.5 原 CPU smoke 使用 `runtime/` 的 1+1 subset；新的 full-shard CPU 路径单独验收。不能把 mini smoke 写成全部正式窗口进入 Trainer。
- 原 package acceptance receipt 将未生成的 unsupported 结构字段统计为 0/0/0；全量真实 Return-birth detector 得到 unsupported 8828、unresolved 0、fixed-support blocked 8828（窗口-未来步事件，重叠窗口会重复计）。旧三个零值不是无 future-birth 的证据。
- 213 次 AirFogSim lifecycle repair 涉及同一 Task 对象的重复集合引用；修复直接保留最远 lifecycle，不修改该对象的 transmitted/computed/returned/done 字段。此结论限于 collection-side sanitation，不是有/无修复两次仿真结果的因果比较。

Source of truth：本文件是入口；具体事实必须回到列出的代码、配置、测试或 artifact。

## STEP 5.5 当前边界

- Formal Dataset v1 已 READY：60 条真实 trajectory、H2/L4、48/12 split、五类 package 与四动作 coverage 均通过机器验收；development Route/Comp 0/0 已不再是 formal Dataset blocker。
- STEP 5.5 当时的正式训练 blocker 是 training seed/batch/epoch/max_steps/patience/budget 未冻结，且 GPU smoke 尚未执行。该历史状态已由上方 STEP 5.6A GPU smoke 证据更新；数值配置 blocker 仍在。
- `formal_dataset=true`、`training_stack=PASS`，但 `full_training=false`、`gpu=false`、`locked_test=false`、`performance_claim=false`。

## STEP 5.1A/5.1D target boundary

- 初版 STEP 5.1A 的 horizon 2+ Motion anchor 与 future-row-order Motion alignment 已确认错误；旧 COMPLETE/FROZEN 证据被 PATCH 取代。当前代码和 non-locked development receipt 已覆盖 local-step semantics、current physical slots 和 current model CSI relation slots，PATCH target contract 已重新冻结。
- Future Target 保持 additive namespace；5.1D 只在 target encoder/posterior/decoder/loss 路径读取它，STEP 4.3B encoder 和 STEP 4.4 current prior 不读取 target。
- Loss/posterior/KL/metric 已有 CPU paired integration evidence；STEP 5.2 已补齐 CPU training-loop/optimizer smoke，但 full training、GPU、planner 和 `locked_test` 仍未开始，artifact 不是正式 Dataset 或性能证据。

## Step 2.4 raw boundary observations

- AirFogSim reports vehicle `angle` in degrees and UAV `angle`/`phi` in radians; the contract distinguishes observation `heading` from UAV action `azimuth_rad`.
- Across the real trace, the simulator can report `-100.0 m/s^2` when canonical `(v_t-v_{t-1})/delta_t` is about `+100.0 m/s^2`. The simulator remains unchanged; fields are now explicitly raw versus canonical.
- Some live nodes do not expose a `cpu` key in `FogProfile`; Raw records `null + observed_mask=false + CPU_NOT_EXPOSED_IN_FOG_PROFILE`. Dataset/Tensor must preserve this missingness.
- Historical Step 2.4 boundary: Raw Trajectory Layer was frozen while Dataset/Tensor and graph/model/loss/planner remained unverified. Current update: Dataset/Tensor and STEP 4.3A Typed Graph Builder are now frozen; Encoder/model/loss/planner remain unverified.

- AirFogSim cloud profile key mismatch remains an observed simulator/config limitation: `cloudServer_4` may expose no `cpu` key in the example profile, so the runner records Comp no-op rather than fabricating capacity. This is outside Step 2.4 communication semantics.

## 1. 新定义仅部分实现

- Documented Intent：最新 `00–06` 要求严格 Physical/Information 双图、Route/Comm/Comp/UAV 四类动作、主要面向 Physical/Communication 未知动态的 RSSM、逐步学习—规则—动态图闭环和真实反馈重规划。
- Actual Implementation：STEP 4.3A 已实现严格 typed graph，STEP 4.3B 已实现 Definition 03 encoder 与 aligned `Z_t^{PI,L_g}`，STEP 4.4 与 5.1D 已接入新的 World Model/loss CPU path；旧模型代码仍使用混合语义 `physical_edge`，不属于当前新链路。Training Loop 和 planner 尚未接管。
- Evidence：`docs/PIJWM_IMPLEMENTATION_TRACKER.md`、`docs/implementation_records/STEP_01_AUDIT.md`、`STEP_01_DATA_GRAPH_AUDIT.md`。
- Affected Files：旧 tensor/model/loss/training/planner、AI_CONTEXT 旧 P4 描述和旧 checkpoint/result。
- Conflict：STEP 4.3A builder acceptance 只能证明 current graph representation，不能证明 Graph Encoder、World Model 或完整新定义已经实现；旧接口、测试或两个 seed 验收也不能补足该证据。
- Status：Raw Trajectory / 01、当前最小 Dataset/Tensor / 02、STEP 4.3A builder、STEP 4.3B encoder、STEP 4.4 World Model、5.1B primitives/paired integration 与 5.1D CPU closure 已完成并冻结；Training Loop、Planner 与正式性能仍等待后续授权。

## 2. 研究边界仍需决定

- 通信状态是否足以规则计算 service、外生 task/entity/background load 的未来边界、proposal 训练方式、planner objective/risk/hard constraints/fallback 尚未冻结。
- Codex 不自行选择这些科研定义；相关实现保持停止。

## 2A. STEP 4.2A 当时的图输入缺口（后续状态见 2C-B 与 STEP 4.3A）

- STEP 4.2A 已暴露：position、wireless per-RB CSI、CPU static capacity、已有 Task demand/progress/time fields、wired typed relation 与 Src/Host/Exec/Ret。canonical motion direction 所需 heading/elevation 尚未加入本轮最小 extension。
- Simulator observer 已有但冻结 Raw 未暴露：return size、priority、deadline。`_extract_tasks()` 有真实 getter/TaskSnapshot 来源；后续是否透传属于下一合同，不是本 Patch 的数据实现。
- 当前 Raw 仍不足：可选 wired live queue/load/utilization（不是 03 minimum）；具有 stable ID、Input/Return/DepData type、endpoints、presence、total/rem、multi-hop/route-revision identity 与动作前因果性的 current stateful Flow；dynamic available CPU。
- Wireless structural relation validity 与 CSI observability 已解耦；missing CSI 不得删除 relation，mask=false 的 tensor placeholder 必须为 0。wired valid/no-CSI 同样合法。
- CPU capacity、`A_t^Comp` allocation、Outcome actual service 与 dynamic available CPU 是四种不同语义；不得互相替代。
- STEP 4.3A 使用“当前 presence + 有效 XYZ + 显式 membership policy”物化 Physical representation，没有硬编码 edge/cloud 类别结论；最终 radius/kNN topology 仍未 research freeze。
- 历史影响（STEP 4.2A 当时）：不得直接实现 graph builder；不得用旧 mixed `physical_edge_state`、past hop service 或 outcome 指标填补当前状态。该停止门已由后续数据闭合和 STEP 4.3A 授权解除，但禁止伪造字段的边界继续有效。
- Evidence：`docs/contracts_PIJWM_STEP_04_2A_GRAPH_INPUT_ADDITIVE_EXTENSION_V1.md` 与 Step 4.2A artifact。

## 2B. Stateful Flow source audit

- 当前 AirFogSim `Task._transmitted_size` 是阶段/当前 hop 累计量，完成 hop 后 reset；不能当作定义 03 的 end-to-end current remaining。
- 没有 simulator-issued stable Flow identity 或独立 Return identity；`LogicalFlow`/`CarryingHop` 是动作侧对象，不能替代运行时 provenance。
- `_task_dependencies` 只做 DAG completion gating，当前没有 DepData payload/transfer event。dynamic available CPU、storage、wired queue/load/utilization 也没有可靠 decision-time Raw source。
- Evidence：`code/artifacts/protocols/pi_jwm_step4_2b_stateful_flow_source_audit_v1_20260920/stateful_flow_source_audit.json`；综合 verdict=`FLOW_CONTRACT_NOT_YET_SUPPORTED`。
- STEP 4.2B-PATCH：顶层 verdict 已由 Flow-specific evidence 实际计算并加入篡改负例；其他 graph input gaps 不再参与 Flow verdict。真正的 Flow blocker 是 Input/Return 跨 multi-hop 的动作前 current remaining source-of-truth，以及尚未冻结的 identity/type/端点/route semantics。

## 2C-A. Causal Flow Ledger feasibility

- 真实 transfer event 可证明 task/phase/hop/端点和 delivered service，但不能单独证明 logical end-to-end remaining 或 final-destination delivery。
- 多 hop invariant 只统计最终目的地交付；中间 hop service 不得再次累加。reroute 仍缺 payload holder、保留/重传语义的 causal event。
- 4.2C-A-PATCH 证明 logical destination 已确定时，E2E remaining/final delivery/current holder/same-destination reroute 可由 existing event/state + audit-only replay 派生；`flow_completed` 仅是 stage/hop 语义，禁止当 logical completion。
- 当前 verdict=`CAUSAL_FLOW_LEDGER_FEASIBLE`，由 `ledger_specific_required_evidence` 计算；篡改 verdict 会被 validator 拒绝。destination-change epoch inheritance 和 DepData process 仍是 researcher decision，DAG 不得生成 fake Flow。
- Evidence：`code/artifacts/protocols/pi_jwm_step4_2c_a_causal_flow_ledger_feasibility_patch_v1_20260920/`。在 STEP 4.2C-A 当时长期 Ledger、Raw extension 和 Graph Builder 尚未授权；之后已分别由 4.2C-B 与 4.3A 完成。

## 2C-B. Ledger / Raw 已实现后的剩余边界

- Causal Flow Ledger 与 Raw additive Flow state 已实现；上述“长期 Ledger、Raw extension 未授权”是 4.2C-A 时点的历史描述，已由 4.2C-B 覆盖。
- 真实 non-locked trace 已覆盖直接 Input/Return 与独立 Input 两跳；尚未真实观察 Return multi-hop、same-destination reroute、destination-change Epoch 和 local execution no-flow，这些目前只有 contract fixture evidence。
- 旧无线 Return hook 的 delivered amount 可超过 observer return_size；Ledger 按冻结 min rule 封顶守恒。该 observation 不等于修改 simulator，也不能外推为正式 Dataset 结论。
- Flow Sample/Tensor additive extension 已在 STEP 4.2C-C-PATCH 完成并冻结；其后的 STEP 4.3A Graph Builder、STEP 4.3B Graph Encoder 与 STEP 4.4 World Model Contract 也已完成。Loss、Planner 和训练仍未开始。
- Input multi-hop logical destination continuity 已由真实 trace 闭合；Return multi-hop 和 same-destination partial-hop reroute 仍缺真实 runtime evidence。后者不得被当前 contract fixture 描述成 simulator 已支持。

## 3. 旧 P4 尚未闭合（Historical / Archived）

- Actual Implementation：当前正式 runner 支持三个冻结 seed，前两个已完成。
- Evidence：两份 `single_seed_acceptance.json` 均通过；`docs/registries/deferred_work.json` 将第三 seed 标为 deferred。
- Conflict：两个单 seed 证据不足以形成三 seed 结论。
- Status：保留旧协议边界；`20260832` 不在当前 active queue。
- Boundary：`locked_test_accessed=false`、`formal_performance_claim_ready=false`。

## 4. 全量测试存在历史/环境错误

- 2026-09-10 基线：1643 项为 0 assertion failure、17 errors。
- 已确认类别：缺少 AirFogSim `traci` 环境；旧 teacher fixture 与严格 RB 事件合同不符；旧 directed-dynamic fixture 无有效 calibration link 样本。
- 相比 2026-09-09 的 21 errors，历史 R5/R6 artifact 权限相关 4 个错误在当前权限下消失；这不是科研代码或实验结果变化。
- 影响：不能用全量套件证明物理迁移旧代码完全无回归。
- 不应采取：放宽当前合同、删除测试或修改科研逻辑来制造表面全绿。

## 5. 历史 artifact 控制文件读取曾受限

2026-09-09 受限环境下机器 catalog 曾记录 14 个历史 manifest/control file 不可读；不可读不等于文件不存在或实验失败。2026-09-10 在当前权限下重新生成后，802 个 artifact 记录的读取错误数为 0。该差异属于运行环境权限变化，不是实验状态变化。

## 6. 冻结协议状态字段是历史时刻

`protocol.json` 的 `status=ready_for_gpu_batch_probe` 表示协议冻结时状态；当前运行完成情况必须看后续 run 与 acceptance，不能只读这个字段。

## 7. 组会 PPT 结果滞后

`meeting/PI-JWM_组会汇报.pptx` 的结果页使用 seed 20260831 epoch 22 中间证据，晚于它的正式 epoch 39 结果和第二 seed 结果。PPT 不能作为当前两 seed 的最新验收来源。

## 8. 旧图术语冲突已由新定义替代，模型迁移未完成

- Documented Intent：部分较早材料把通信关系统称为信息边。
- Actual Implementation：`physical_edge_state` 表示有向通信链路；`flow_state` 表示任务数据流信息边；agent 没有独立观测张量。
- Evidence：`code/src/pi_jwm/formal_dual_graph_world_model_v1.py`、`formal_airfogsim_window_v1.py`、当前 tensor contract。
- Affected Files：较早理论材料、旧 PPT 与后续论文表述。
- Conflict：最终理论术语如何命名仍属于科研决策。
- Status：目标定义已由最新 `00–06` 给出；typed Graph Builder、Graph Encoder 与 untrained World Model Contract 迁移已由 STEP 4.3A/4.3B/4.4 完成；Loss/Training/Planner 尚未迁移。

## 冲突记录模板

遇到新重大冲突时必须记录：`Documented Intent`、`Actual Implementation`、`Evidence`、`Affected Files`、`Conflict`、`Status: Awaiting Researcher Decision`，并停止相关科研逻辑修改。

Unverified：没有代码、config、experiment 或可读 audit 支持的问题只能标记为待核验，不能写成确认缺陷。
- STEP 3.1R 已关闭原 DAG source 判断错误：observer 已提供真实 DAG rows，Raw `_capture()` 已接线；当前样本过滤两端不在 anchor input task namespace 的 future-only edges。正式 batch/split preprocessing、数据规模和模型输入选择仍未验收。
- STEP 3.1F-PATCH 已修正 Future Action 的 anchor-only 重编号：anchor visibility 与 History-union numeric index 已分离，validator 和 disappearing-object fixture 已覆盖。4 个非 locked Raw artifact 的 18 个窗口扫描暂未发现 unresolved future reference；该短样本观察不能代替正式 dataset 可用率；未来对象到达的建模方案仍未决定。
- STEP 4.2C-C-PATCH 当时已解决 Flow Sample/Tensor 贯穿与 normalization/semantic completeness；其“Graph Builder Contract 未冻结”边界随后由 STEP 4.3A 关闭。Return multi-hop、same-destination partial-hop reroute runtime 与 formal capacities 仍未冻结；4.2C-C artifact 本身仍只支持 Raw→Sample→Tensor 合同。
- STEP 4.3A/4.3B/4.4 已冻结 typed Graph Builder、Encoder 与 untrained World Model Contract，但 Physical topology mode/radius/k 仍只是 development config；Return multi-hop、same-destination reroute runtime 和 formal graph capacities 仍未获得更强证据。5.1D 已有 CPU loss/KL/metric integration evidence，但 Training Loop、World Model 性能和 formal acceptance 尚未验证。

## 2026-09-19

The real `airfogsim` conda environment completed Step 2.1–2.3 acceptance. The earlier optional-dependency note is historical and no longer blocks Raw-layer verification.
# 2026-09-19 STEP 3.2 boundary

STEP 3.2-PATCH has finalized machine-readable Dataset isolation evidence for the three development trajectories. This remains observation-only and non-locked: formal dataset ratio, Tensor, model, training, GPU, and locked_test are still unopened. Task size is intentionally recorded as `AirFogSim data-unit` because no verified bit/byte conversion exists.

- The small bundle covers only three short development trajectories and cannot support formal split-ratio, scenario-coverage, generalization, or Dataset claims.
- Tensor/model/loss/planner integration remains unimplemented; `formal_performance_claim_ready=false`, `gpu=false`, `training=false`, `locked_test_accessed=false`.
# STEP 4.4 remaining boundary（2026-09-21）

The previous outage blocker is resolved: outage is an independent known stochastic event, and learned service residual is closed. STEP 4.4-PATCH3 is COMPLETE / FROZEN. Frozen current-side input cannot determine Return requirement when no typed Return slot exists; the adapter preserves this as unknown and blocks false final completion. Future-only Return Flow birth remains explicitly unsupported because v1 cannot create new object slots. Definition 05 must mask, exclude, or classify windows crossing that boundary. Model accuracy, posterior/prior training loss, KL/overshooting, calibration, formal capacities, Planner behavior, and performance remain unverified. Physical topology parameters remain development-only; Return multi-hop and same-destination partial-hop reroute retain their prior evidence limits.
# STEP 5.1B-PATCH Definition 05 implementation boundary（2026-09-22）

- Decisions are frozen and the 5.1B-PATCH CPU Loss/Posterior/Metric primitives are COMPLETE/FROZEN FOR CPU DEVELOPMENT PRIMITIVES + PAIRED INTEGRATION through 5.1D.
- 5.1A target tensor now carries normalized Motion and future per-RB CSI with explicit masks; 5.1D consumes them only in target encoder/posterior/loss.
- STEP 4.4 real state uses raw position while Comm CSI follows the normalized graph path; the paired receipt tests the normalized-loss/raw-rule bridge. Unified support is 10/74.
- Historical loss/runner/checkpoints are incompatible as complete implementations because they use old NLL/downstream losses/KL balancing/overshooting/staged freezing/P4 selection semantics.
- Therefore training is NO-START, not a GPU blocker. Receipt evidence remains development-only: `training=false`, `optimizer_step=false`, `gpu=false`, `formal_dataset=false`, `locked_test_accessed=false`, `performance_claim=false`.

# STEP 5.1C-PATCH remaining boundary（2026-09-22）

- Unified identity and normalization lineage is closed for the 12 non-locked development windows, and 5.1D proves rebuilt 4.3A/4.3B/4.4 execution on that bundle.
- Historical 8/44 model artifacts remain incompatible with the 10/74 target contract; the new unified bundle is the only paired development evidence.
# 2026-09-22 STEP 5.1C lineage alignment

- Historical model artifacts and STEP 5.1A targets came from different development lineages (5 vs 12 samples; 8/44 vs 10/74 support). The old 5.1B receipt reused one carrier and prefix-truncated targets; that receipt is not acceptable for closure.
- All 12 target windows now pass the real 4.2A graph amendment and 4.2C-B/C Flow path. Additive unified bundle: `code/artifacts/protocols/pi_jwm_step5_1c_unified_development_bundle_v1_20260922/`.
- Remaining issue: unified 4.3A/4.3B/4.4 paired rebuild and 5.1B model/target pairing are now closed by 5.1D-PATCH. Exact upstream train lineage and runtime prior-target isolation passed; the evidence remains CPU/non-locked and does not authorize training automatically.
# STEP 5.1D boundary（2026-09-22）

Unified chain 已闭合为 untrained CPU development evidence。真实 12-sample bundle 的 Route/Comp non-empty coverage 均为 0，仅 explicit no-op path 已验证；这保留为未来 formal training/data coverage gate。Training Loop/optimizer、CPU tiny-data overfit、GPU/formal Dataset、baseline、Planner 和 performance claim 仍未实现；下一步必须单独授权 STEP 5.2。
## 2026-09-22 STEP 5.2-PATCH closure

- STEP 5.2 的 current latent 已改为 current-observation posterior；Future Target posterior teacher 与 Future Target Encoder 在 validation 的 runtime 调用为 0。
- Validation `L_Val` 现在按 horizon 跨完整 validation set 聚合 Motion/CSI numerator/count；不再平均 sample-level normalized loss。
- Checkpoint resume 现在拒绝错误 data identity、normalization provenance 或 architecture-critical config；compatible reload 已通过。
- 仍未解决且不属于本 Patch：tiny-data overfit、full training、GPU、formal Dataset、locked_test、baseline、Planner、performance claim；Route/Comp non-empty development coverage 仍为 0/0。
## 2026-09-22 STEP 5.3-PATCH result

- 修正后的 bounded CPU preflight 为 `LEARNING_SIGNAL_GO`，但 `TINY_OVERFIT_NO_GO`：1-sample Stage 1、1-sample prior H1/H2 和 2-sample 正常 1→2 均有双 family learning signal、无 NaN/Inf；强 tiny-overfit 的 50% relative-drop + final normalized MSE<=1.0 未通过。
- raw metric 已改为只反归一化 target 一次，并写出 Motion x/y/z/speed 与 CSI dB 指标；CSI scale audit 显示 decoder 初始约 0 dB 而目标约 98–99 dB，当前记录为初始化/优化难度观察，不改 0.5/0.5 权重。
- 独立 fresh-run、checkpoint resume、phase-specific gradient audit 和 leakage audit 均已写入 receipt/artifact。
- CSI loss 仍明显高于 Motion，但 train-only normalized CSI std 约 1.04、Motion std 约 0.16，当前证据不支持 normalization bug；没有修改冻结的 0.5/0.5 权重。
- 部分 future posterior/target encoder steps 梯度为 0，已记录 zero-gradient step count；各组均有 finite learning signal 和参数更新，不构成持续性 gradient starvation。
- 该结果不开放 STEP 5.4 或 GPU；需要先做 bounded CPU tiny-overfit diagnosis。Route/Comp non-empty coverage 仍为 0/0，full training/formal Dataset/locked_test/performance claim 仍关闭。

## 2026-09-22 STEP 5.3D result

- Scale bridge machine check passed exactly for fixed `[0,1]`: actual normalized CSI MSE equals `(raw prediction - raw target)^2 / csi_std^2` aggregation for H1/H2.
- Baseline 200-step CPU run remains `TINY_OVERFIT_NO_GO` (H1 `329.3315→117.6610`, H2 `332.8831→119.7404`). Mean-bias diagnostic reaches H1 `1.0935→0.1405`, H2 `1.1040→0.1633`, but this is diagnostic evidence only.
- Current interpretation supports raw-output initialization/conditioning bottleneck; no formal initialization or normalized-output bridge has been selected. Researcher decision is required before any such change.

## 2026-09-22 STEP 5.3E closure

- raw CSI decoder + train-only CSI mean bias 已由研究者明确选定并正式接入 CPU Trainer；normalized-output bridge 仍是未来可选 ablation。
- tiny-overfit gate 在固定 `[0,1]` development subset 上通过，但不外推为 formal training、泛化或性能结果。
- Route/Comp non-empty development coverage 仍为 `0/0`，继续作为 future formal data coverage gate。
- STEP 5.4：Formal Dataset 不存在；正式 `L`、Physical topology、Dataset scale/seeds 和 training budget 未冻结；CPU dry-run 只支持 `GPU_CODEPATH_PREPARED`，没有 CUDA 证据。
- STEP 5.4-PATCH：generic package 与真实 Trainer CPU dry-run 已闭合；L=4 只有 config fixture，`L_gt_2_runtime_verified=false`；formal Dataset、CUDA 和 formal training 仍阻塞。
- STEP 5.4-PATCH2：四动作 adapter 与 CPU device portability 已闭合；Route/Comp 仍无真实 development coverage，正式 L/topology/budget 未冻结，CUDA 未验证。
# 2026-09-24 STEP 5.6B 预启动边界

正式 runner 仍须通过独立 Go/No-Go、精确 Git source 同步及 detached launch 的持续进度检查。此源码快照中的 `formal_training=false` 为启动前状态；启动后的实时事实应读远端 heartbeat。H1/H2 step 时间尚无实测，38.65 小时是按 horizon 比例的估计，不是训练结果。`locked_test`、baseline、Planner 和性能声明仍关闭。
# 2026-09-28 STEP 6.2A blockers

- Deadline, aligned arrival/elapsed, priority and Return-support state need additive Planner-only causal exposure; current frozen Formal Raw/Tensor/World Model path does not provide the complete side-state.
- `B_Tx` remains partially supported because cross-hop E2E remaining and stable route/epoch evidence are incomplete.
- Route effort has no candidate-independent normalized denominator.
- Therefore `STEP_6_2B_READINESS=BLOCKED`. Do not derive missing fields from Future Target or start 6.2B automatically.
# 2026-09-28 当前阻塞：Route 状态语义

4.2C-C `route_node_indices` 是剩余目的节点列表；4.4 规则以“含 holder 的完整路径”索引并在 Route action 后保留旧数组。真实规则负例复现 hop 完成但下一跳不推进。Planner side-state 无法合法改写 frozen model state；因此多跳/重路由 `B_Tx` 和 STEP 6.2B BLOCKED。另需注意正 `required_returned_size` 不代表本地计算必有 Return：仿真器还比较计算节点与返回目的地。
2026-09-30：future Return birth 仍是固定支持限制；H4 readiness 为 `SUPPORTED_WITH_MODEL_OBJECTIVE_SUPPORT_LIMITATION`。3080 Ti 短稳态 10.9154 tps 推算完整矩阵约 53.79 小时，但 B_WM1024 主机存储容量诊断的长预算速度较慢，故这不是实测完整矩阵工时。batch32/64 在最小预算 CEM K4 的完整 H4 为零，冻结 batch16。

## 2026-10-02 09:09 Stage A 只读备份连接恢复

01:00 UTC心跳中SFTP连接重置（10054），发生在只读source核对；重新连接确认原runner PID1663持续正常运行，未重启搜索。重试后305份完成结果已逐文件SHA备份并独立验身份，无duplicate、source drift、NaN/Inf或scorer exception。此事件属于已恢复的备份连接中断，不是正式搜索崩溃或科研阻塞。Stage A继续RUNNING；唯一下一动作继续监控/备份，Stage B=NOT_STARTED、SEARCH_METHOD=NOT_SELECTED、locked_test=false。机器记录：`code/artifacts/protocols/pi_jwm_step6_3d_validation_stage_a_v1_20261001/snapshots/20261002T010938Z_backup_connection_recovery_receipt.json`。
## 2026-10-10 STEP 6.4J H4 scoreability

r39 的 receipt 只保存集合级统计，没有保存每个 candidate 的 fixed-support rejection reason。已确认源码存在 `UNSUPPORTED_FUTURE_RETURN_BIRTH` 边界，但不能把 468 个 complete H4 全部归因于此。需要研究者决定是否授权已有结果的 CPU 只读 ledger 重放；在此之前不扩大 24×64，不改 scorer/World Model，不启动 GPU 或 `locked_test`。


## 2026-10-11 R1 新增阻塞边界

- Task_5 的真实失败是 `TASK_FAIL_OUT_OF_TTI`：Return route 被 `_updateTask` 消费后，旧 `last_transmission_time` 未同步，且当前决策没有 RB assignment；失败早于 wireless，不是 deadline。
- UAV0→UAV1 在当前 Raw/Model 中有 U2U relation；本轮分类 `TEMPORARILY_NO_SERVICE`，不支持“物理不可达”或“图缺边”结论。
- Frozen WM 的 Shadow 新 Flow 可以递归 H1–H4，但该 slot 使用 zero cold start，且不构成正式 Route candidate；正式 A/B Objective 可比性仍未建立。
- 进入 6.4M 前需研究者决定 Route、RB assignment、Flow birth 与 TTI/lifecycle 的顺序合同；不自动改 Scorer、Planner 或模型。
## 2026-10-11 — Route–Comm–Flow 合同阻塞

- AirFogSim compatibility path 在 Route birth 后仍使用旧 `last_transmission_time`，Task_5 可在 wireless allocation 前 `TASK_FAIL_OUT_OF_TTI`；是否采用新 Return clock 是研究者决定项。
- 正式 Planner 的 Route 是 explicit NOOP，冻结 World Model/Scorer 不支持 future Return birth；新 Flow 的 slot/graph/hidden/cold-start 和 objective burden/cohort 不能由隔离 binding 代替。
- 6.4M 同根 A/B 只在参考状态机成立；正式 H4 compatibility 与 Scorer comparability 仍 `NOT_ESTABLISHED/BLOCKED`。
