# ForceBench 仿真与推理环境

2026-12-03 当前全矩阵重测：八种方法统一使用原版辅助释放、seed 42 × 200 场景、
单环境、每卡串行。DP 完整执行 8 步；π0/civi-π0 经用户确认完整执行 50 步。
观测及力矩处理仍逐控制帧更新。矩阵计划版本为 4，目录为
`experiments_8/evaluations_full200_seed42_chunk8_pi050_original_release`。
教师复用下述本机正在进行的同口径 200 场景重测，不重复启动。
civi-π0 从 5000 步检查点改为 4090 0/1 双卡续训，总 batch=4、固定 20000 步；
GPU 1 的评测队列等待训练释放锁，避免与双卡训练重叠。GPU 0 训练后测 civi-π0；
GPU 1 依次测 ImageNet DP-T、DINO DP；GPU 2 依次测 civi-DP ImageNet、π0；
GPU 3 依次测 DP-Force、civi-DP DINO。原训练权重和旧评测结果均保留。

2026-12-03 最新追加要求：重新使用 **ForceBench 原版夹爪辅助卸力逻辑** 测教师成功率。
本机的保持最后命令版 chunk8 测试已停止，完成的 3 个场景保留，不混入本轮统计。
新一轮为同一 198k 教师、seed 42、全部场景 0–199（先 31）、单环境、完整执行 8 步，
使用 `evaluate_teacher.py --gripper-hold-mode measured_state`：结束后的 8 个控制步，以及
已完成 clone 的等待阶段，均恢复上游的 `(measured_gripper + 1) / 2` 目标。
这不是强制全张开；它可能卸掉夹持力使箱子落下。任务成功判据保持上游原样。
结果单独写入 `outputs/forcebench/chunk8_comparison_20261203/teacher_execution8_seed42_full200_original_release`，
服务 `civi-forcebench-teacher-chunk8-original-release`。每个回合记录释放模式、稳定帧数、
最后控制目标和稳定阶段目标，并标出成功是否只出现在最终稳定阶段。
默认模式仍为 `last_policy_command`，此次仅通过显式参数恢复原版；旧八方法队列仍暂停。

当前新增实验以 [八方法队列](README.md#current-eight-method-weight-sort-queue-updated-2026-12-03)
为准：策略种子固定 **42**，测试数据集全部 **200 个初始场景（0–199）**，共 200 回合／方法。
旧的 25 场景 × 4 种子结果保留在 `experiments_8/evaluations`；本轮结果写入
`experiments_8/evaluations_full200_seed42_holdcmd`。旧 `evaluations` 和
`evaluations_full200_seed42` 含有下述结束阶段夹爪问题，保留作审计，不与修复后的结果混用。
下文场景 300–499 的部署记录也属于此前计划，已被替换。

2026-12-03 回放确认：原评测在结束后的 8 个控制步，以及其他 clone 结束后的等待阶段，
用夹爪当前测得的开口代替最后的控制目标。夹住箱子时当前开口不等于闭合目标，
这会卸掉夹持力。场景 31 的相同 1500 步动作对照中，原逻辑把开口目标从 0 改为
0.679，箱子从 z=0.211 m 掉到 0.036 m，才被计为成功；保持最后命令时 z=0.198 m，未成功。
现改为保持最后实际执行的夹爪命令；成功判据未改变。证据见
`outputs/forcebench/replay_audit_20261203/teacher_019_031_{default_settle,hold_gripper}/simulation/settle_audit.json`。
官方 `box_released` 仍使用实测开口阈值；开口本身不等于已经没有接触，需结合轨迹解读。

夹爪是策略输出第 7 维，-1 闭合、+1 张开。三个策略服务均支持
`--gripper-ema-alpha`，默认 1（原样通过）；诊断用 0.5：
`filtered[t] = 0.5 * command[t] + 0.5 * filtered[t-1]`。
只滤波实际执行的命令，每个回合重置，不预先处理未执行的 action chunk。
滤波会延迟开合，不能补出策略从未预测的抓取或释放。本轮正式矩阵仍为 alpha=1。

2026-12-03 额外教师对照：`teacher_server.py --execution-steps 8` 缓存本次预测的全部
8 个未来动作，按 15 Hz 依次执行，再重新采样；传输层仍是 `execute_chunk=1`，
每个控制步更新 AV1、RGB 历史、力矩滤波和 20 帧力矩窗口。不能仅将模拟器参数改为 8，
否则现有服务会收不到中间观测。默认 `--execution-steps 1` 保持原行为。
缓存的 XYZ 增量使用预测时的同一个 TCP anchor；夹爪滤波只作用于当前执行命令。
额外测试目录为 `outputs/forcebench/chunk8_comparison_20261203/teacher_execution8_seed42_full200`，
种子 42、场景 0–199（先跑诊断场景 31）、单环境、本机 5090、DDIM 8、夹爪滤波关闭。
进度见该目录 `status.json` / `partial_results.json`；完成后才生成 `results.json`。
服务名 `civi-forcebench-teacher-chunk8`。正式八方法队列仍暂停；本对照沿用上游任务成功判据，
仅使用已修复的结束阶段夹爪保持逻辑，不将其与旧版自动卸力的成功率直接作因果比较。

额外 XYZ 增量教师独立保存在
`/media/lcy/数据/data/civi/forcebench_weight_sort_20261203_delta_xyz`，不覆盖绝对位置权重。
准备命令为 `python -m tools.forcebench.prepare_position_delta_teacher --source <绝对位置缓存> --output <新缓存>`。
XYZ 监督为未来绝对目标减当前实测 TCP 位置，整个 action chunk 共用当前 anchor，旋转和夹爪不变。
仅重新拟合训练集有效窗口的 XYZ 归一化；原相机、力矩处理和 180/20 划分不变。
动作表示和变换随 checkpoint 保存，服务端使用每次观测的当前 TCP 位置恢复绝对目标。
训练从头开始：batch=128、上限 100 万步、每 2000 步验证、验证 batch=32、patience=20。
原绝对位置最佳权重来自 batch=32 的训练，因此二者不是训练历程完全相同的严格消融。
5 张 GPU 各自串行，训练与推理不在同一张卡上重叠。
当前相机路径先进行一次 AV1 编码／解码，再执行保存的 RGB 预处理；学生接入
`matrix_server.py`，π0 接入 `pi0_matrix_server.py`，所有分支每个控制步更新传感器历史。

源码在 `third_party/forcebench`，来源为
<https://github.com/forcebench-platform/ForceBench/tree/31acf7353d2f723985e6576a5708f67a81707d61>。
固定版本 `31acf7353d2f723985e6576a5708f67a81707d61`，不使用本机另一份包含修改的
`/home/lcy/code/ForceBench`。安装环境、外部资产、日志均与训练环境隔离；不修改
`fdp`、LIBERO、OpenPI 的依赖，不更换当前训练数据或权重。

## 安装与启动

依赖锁定为 Isaac Sim 6.0.1.0、Isaac Lab 3.0.0b2.post1、PyTorch 2.11.0 CUDA 12.8。
`isaaclab` wheel 的 SHA256 为
`dd32886588479ffd70f7348019aeac1582eb9ad16c40244f41d9f458f96f73c3`。
Python 使用独立的 `third_party/forcebench/.venv-sim`。所有命令从 CIVI 根目录运行。
本机 Python 为 3.12.3（官方参考记录为 3.12.13）；补丁版本差异保留在验证报告中。

本机安装由 `civi-forcebench-sim-setup.service` 继续执行，可随时检查：

```bash
systemctl --user status civi-forcebench-sim-setup
journalctl --user -fu civi-forcebench-sim-setup
cat third_party/forcebench/.local/setup-stage
```

只有 `setup-stage` 为 `validated`，且 `.local/latest-validation` 指向的 JSON 中
`passed: true`，才表示 GPU 与传输检查完成。`downloading` / `installing` / `failed`
或 service 失败均不表示环境可用。当前网络下载采用官方哈希约束的分片续传，
临时下载工具、完整依赖锁、缓存均在 `.local/`；未修改系统 DNS 或代理设置。
GPU 检查会等待至少 11 GiB 空闲显存，不会停止当前训练服务。

2026-12-02 本机对剩余依赖换源：25 个可取得相同 SHA256 文件的包使用华为云
PyPI 镜像，PyTorch / Triton 使用官方 `download.pytorch.org`，Isaac Sim 核心
扩展缓存继续使用 NVIDIA 官方源。具体覆盖地址记录在
`.local/source-overrides.json`，只影响本次安装；原始依赖锁、文件名及 SHA256
保持不变，已有完整包和下载分片继续复用。安装完成仍以 GPU 验证结果为准。

```bash
# 新机器先提供支持 venv 的 Python 3.12，再执行：
bash tools/forcebench/setup_sim.sh

# 检查模块和 Weight Sort 资产，不会启动仿真。
bash tools/forcebench/sim.sh -m forcebench doctor --task weight_sort

# 真正的 GPU reset/hold/RGB/wrench 检查；输出目录必须全新。
bash tools/forcebench/sim.sh tools/validate_simulation.py \
  --assets "$PWD/third_party/forcebench/.local/assets" \
  --output "$PWD/outputs/forcebench/scratch/validation/weight-sort-check" \
  --tasks weight_sort --steps 10 --single-env-check

# 合并 CPU hold server 与实际模拟器的 WebSocket 检查：
bash tools/forcebench/sim.sh "$PWD/tools/forcebench/validate_runtime.py" \
  --output "$PWD/outputs/forcebench/scratch/validation/full-runtime-check"
```

`sim.sh` 工作目录切换到 ForceBench，因此传给 Python 的项目外路径必须用绝对路径。
此脚本用于无窗口评测，会清除继承的桌面显示变量，避免后台服务触发 GLX 错误。
模拟器与模型服务分进程、分 Python 环境；模型服务继续使用其原有依赖。
默认只准备当前训练对应的 Weight Sort 资产。其余任务代码已包含在仓库内，但不能
仅凭 task registry 存在就宣称其资产和物理仿真已验证。

## 评测契约：不能照搬 LIBERO 参数

| 项目 | ForceBench / 当前 CIVI 要求 |
|---|---|
| 时钟 | 物理 60 Hz，控制及观测 15 Hz；时间戳使用仿真步数 / 15，不用墙钟 |
| 相机 | `main` → CIVI `side`；`wrist` → CIVI `wrist`；RGB uint8 HWC 224×224，不翻转、不交换相机 |
| 传输 | raw RGB，禁止无意增加 JPEG 有损压缩；训练源 AV1 视频与实时渲染仍有压缩域差异 |
| 动作 | 绝对 TCP xyz（米）+ roll/pitch/yaw（弧度）+ gripper；多环境时位置已减去各 clone 的原点，不能再次加减偏移；不是 LIBERO 的位姿增量 |
| 夹爪 | 策略 -1 关闭 / +1 打开；官方 evaluator 转成 [0,1] 开度一次 |
| wrench | `force_sensor_joint_raw`；Fx,Fy,Fz,Tx,Ty,Tz；腕手关节坐标系、parent-on-child、未重力补偿 |
| 滤波 | 原始 wrench 交给 checkpoint 保存的预处理；不拿 Isaac 的 smooth/world/compensated 字段替换，不重复滤波 |
| 当前 CIVI | 保存的 15 Hz / 因果 8 Hz 一阶滤波、20 帧历史、0.15 N / 5 帧防抖；以实际 checkpoint 为准 |
| 数据划分 | 当前 180/20 episode split seed 61；验证 loss 选择权重，不用正式成功率选权重 |
| 环境种子 | 官方测试 300–499；训练数据 0–199；每个场景完整重置，不只重置机械臂 |
| 策略种子 | 与环境种子分开记录；模型随机数应按 episode 独立，不能由并发请求顺序决定 |
| 成功 | 官方任务判定：正确容器 + 释放 + 稳定，不能把中间动作完成当成功 |
| 时限 | 正式协议每回合 1500 控制步；smoke 的短时限仅用于环境验证 |
| 动作块 | 论文 π0 是预测/执行 50/50；CIVI DP 使用自己的 checkpoint horizon，不能把 5 个去噪步当 5 个执行步 |
| 历史 | DP 的两帧必须是连续控制帧；wrench 每控制步更新，不能只在动作块查询时更新 |

官方 evaluator 的 `openpi_ws` 可以接 π0 类型的策略服务器。CIVI 教师现已通过
`tools/forcebench/teacher_server.py` 接入 `forcebench_ws`，使用 checkpoint 自带的
在线预处理；不能直接把现有 LIBERO HTTP server 指向此环境。学生服务仍待接入。
尤其默认 evaluator 只在需要新动作块时采集图像；在没有实现连续观测传输前，
不得宣称 `execute_chunk > 1` 的两帧 DP 与训练时序等价。教师服务强制要求连续控制步，
使用 `execute_chunk=1`。环境安装本身只做检查；下节单独的教师评测任务在验收通过后启动。

## 已安排：环境验收后先测试教师

2026-12-02 按用户要求，`civi-forcebench-weight-teacher-eval.service` 已安排为先等待
`civi-forcebench-sim-setup` 的 GPU/通信验收，再跑真实教师 10 步闭环检查，最后评估
Weight Sort 测试场景 300–499，共 200 回合。使用本次训练的 `teacher/best.pt`
（19.8 万步 EMA），策略噪声 seed=42，DDIM=8，每次执行一个动作，最多 1500 控制步。
相同策略种子在每个 episode 重置；各并行环境的历史和随机数独立维护。
这套 DP 的单步执行与论文 π0 的 50 步执行不同，结果应保留此协议差异。

```bash
systemctl --user status civi-forcebench-weight-teacher-eval
journalctl --user -fu civi-forcebench-weight-teacher-eval
cat outputs/forcebench/evaluations/weight_sort_teacher_198k_20261202/status.json
```

结果目录为 `outputs/forcebench/evaluations/weight_sort_teacher_198k_20261202`。
`partial_results.json` 随每批两回合更新，`results.json` 只在 200 回合完成后生成。
短程检查不纳入成功率。环境安装或验收失败会停止该任务，并保留错误状态。
当前 Weight Sort 蒸馏训练继续运行。

教师在线接入已用实际最佳权重完成 CPU 原生推理对齐和真实 WebSocket 回环检查，
记录在 `outputs/forcebench/scratch/preflight_20261202/teacher_server_alignment.json`
与 `teacher_loopback.json`；这两项仍不代表仿真成功率已经测出。

### 2026-12-02：测评停止，训推一致性检查

环境于 17:28 通过 GPU/通信验证。用户随后要求停止教师测评并检查训推一致性；
`civi-forcebench-weight-teacher-eval` 已停止，完成的 10 回合结果保留（0 次成功），
未继续正式测评。启动/通信验证不等于验证了历史演示与当前物理运行时的一致性。

检查报告在 `outputs/forcebench/scratch/train_infer_audit_20261202/summary.json`：

- 全部 200 条、91,368 帧的 parquet 数值与 HDF5 一致，滤波/20 帧历史与训练缓存完全一致。
  数据集浮点时间戳与在线 `step/15` 造成的六通道最大误差为 `7.39e-6`（原单位），
  接触标签无差异；checkpoint 的归一化参数一致，无重复归一化。
- 抽查 8 条视频轨迹、80 个相机帧，解码 RGB 与训练缓存逐像素一致；另用独立 FFmpeg
  解码 12 帧，也与 PyAV/HDF5 一致。未发现相机互换、翻转、RGB/BGR 或帧序错误。
- 40 个真实 GPU 窗口使用相同缓存输入和噪声，训练验证采样与 native 推理输出完全一致。
  在线重新编码图像后，XYZ 各分量最大差异小于 0.7 mm。
- 训练输入是有损 AV1，实时输入是原始 RGB。对同一批实时图像做因果 AV1 近似后，
  10 个窗口的位置预测最大变化约 4.46 mm；原始发布编码 CRF 尚未独立核实，
  不能将这次近似当作完全还原，也未证明其导致全部失败。
- 用 seed 0 的原始专家动作回放，前 120 帧三维 TCP 位置向量 RMSE 为 5.49 cm
  （XYZ 分量合并 RMSE 为 3.17 cm）。省略 evaluator 额外复位的诊断变体没有消除差异。
  完整专家动作回放在第 305 步成功；此结果属于动作回放，不是教师成绩。
- 10 条失败的教师轨迹均没有发出闭爪指令，失败发生在抓取前。当前证据没有确定
  失败根因；需区分历史演示/运行时的轨迹差异、视觉压缩域差异与闭环策略行为。

本次仅增加诊断脚本与报告，未改训练目标、权重、模型服务行为或官方模拟器源码。
`audit_teacher_alignment.py` 检查离线链路，`replay_alignment_probe.py` 用录制动作
诊断实时传感器；两者均不应计入教师成功率。

### 2026-12-02：教师续训及在线 AV1 处理

教师从原 `teacher/latest.pt` 的 **200,000 步完整状态**续训，输出到
`/media/lcy/数据/data/civi/forcebench_weight_sort_20261202/teacher_b128_resume200k`。
保留模型、AdamW、EMA、随机数状态、原最佳 198,000 步及早停计数 1。
训练 batch **128**，总步数上限 **1,000,000**（最多再训 800,000 步），
每 2,000 步验证，patience **20**。验证 batch 独立固定 **32**，保留历史验证
噪声和指标口径。原来 200,000 步为达到上限，并非早停。

学习率沿用基础值 `1e-4`，将原余弦计划的总长度扩展到 1,000,000 步；
在 200,001 步恢复为约 `9.05e-5`，而非继续使用旧计划末尾的零学习率。
180 条训练轨迹有 82,233 个窗口；原训练 `200000*32/82233 = 77.83` 个
等效 epoch。随机窗口为有放回采样；若续训达到新上限，累计等效 epoch 为
`(200000*32 + 800000*128)/82233 = 1323.07`，早停可能提前结束。

`run_weight_sort_local.sh` 已按上述配置运行。旧学生在 renderer 第 41 轮后暂停，
checkpoint 保留在 `student/`；续训结束后从最终最佳教师重新训练独立响应头、
RenderNet 和 civi-DP，写入 `student_teacher_b128/`。下游 DP 仍为原 batch 32、
20 万步上限和早停。渲染传输服务只等待新版学生，4090 上 π0 基线不受影响。

教师服务及 evaluator 现在默认 `--image-preprocessing lerobot_av1`，在原始
模拟器 RGB 进入视觉编码器前做 AV1 编码再解码：15 Hz、yuv420p、GOP 2、CRF 30。
发布视频已确认前三项；CRF 来自本机 LeRobot 默认值，不能证明历史发布编码参数。
每个相机、每个回合独立维护编码历史；偶数帧用当前帧重复替代未来帧，奇数帧用
前一关键帧和当前帧。此为因果近似，不声称完全还原离线编码。wrench 处理不变。

服务握手与评测 protocol 均记录该参数；使用新输出目录，不能接续旧 raw RGB
成绩。`--image-preprocessing raw` 用于对照或已解码的训练视频，避免重复压缩。
5 项会话/编码测试通过；实际 GPU 教师回放 16 个连续双相机观测，自动 AV1 与
手动先压缩再输入的动作完全一致，wrench 历史及回合重置检查通过，报告为
`outputs/forcebench/scratch/train_infer_audit_20261202/live_av1_integration.json`。
连续回放（相同逐步推进的扩散 RNG）还发现：step 15 的 raw/AV1 动作目标相差
249.28 mm，独立重跑可复现。这是动作目标切换，不是机器人实际定位误差。
该时刻 AV1 目标距录制专家目标 1.95 mm，raw 目标距专家目标 250.66 mm；
前 15 帧两种输入的动作差异为 0.97–5.95 mm。说明此前 10 个抽查窗口的
4.46 mm 不是影响上限，但单帧更接近专家仍不足以证明闭环成功率改善。
逐帧数据见 `live_av1_sequential_sensitivity.json`，和原 10 窗口报告的噪声/时刻
采样口径不同。编码耗时实测双相机平均约 33 ms，不改变 `step/15` 的力矩时钟。
正式成功率评测仍保持停止。

### 2026-12-02 21:14：按用户要求重新启动教师评测

续训在 238,000 步因 patience 20 结束；最佳仍为 198,000 步，与原最佳权重的
SHA256 一致。本轮读取 `teacher_b128_resume200k/best.pt`，使用
`--image-preprocessing lerobot_av1`，在本机 5090 上评测 200 回合：环境种子
300–499，2 环境并行，策略种子 42，DDIM 8，每次执行 1 步，15 Hz 控制，
每回合最多 1,500 步。学生蒸馏继续并行运行。

服务为 `civi-forcebench-weight-teacher-eval`，已通过双环境 10 步启动检查并
进入正式种子 300/301。新结果独立写入
`outputs/forcebench/evaluations/weight_sort_teacher_198k_av1_20261202/`；
`status.json` 为进度，`partial_results.json` 在每组回合结束后更新，最终为
`results.json`。原 raw RGB 的 10 回合结果保留，不与本轮混合。

### 2026-12-02：迁移教师评测至 4090

用户要求将教师测试迁到 4090 后，已停止本机
`civi-forcebench-weight-teacher-eval`。本轮停在首组 300/301，尚无完整回合，
不计入成功率；本机 `civi-forcebench-weight-local` 学生蒸馏继续。

远端部署目录为
`/home/djhpc/civi_forcebench_weight_sort_20261202/teacher_eval_4090/`，位于
4 TB `/home` 数据盘。复用 `distill_benchmark_20261202/teacher.pt`，其 SHA256
与本机 198k 最佳教师一致。评测命令支持 `--device cuda:2` 和 `--dino`，
仅改本机路径和设备选择，仍严格加载 checkpoint 的 EMA 权重。Isaac Sim
关闭多卡渲染，并让渲染、物理和教师使用同一张指定卡；0、1 号卡留给原定
civi-π0 队列。

部署脚本及固定 wheel 清单位于
`outputs/forcebench/scratch/migrate_teacher_4090_20261202/`。远端环境需要重新
安装和验证，不能将本机的通过标记复制过去。迁移状态以远端 `setup-stage`
和后续 `evaluation/status.json` 为准；安装或排队不代表已开始正式回合。

Tailscale 恢复 IPv6 直连后，21.7 MB 文件实测传输约 4.61 MiB/s，已改用本机
`civi-forcebench-4090-eval-transfer` 自动同步已下载并校验的 wheel 和已准备的
场景资产。远端源码已通过 `git fsck --connectivity-only`，与本机同为上述
固定 commit。远端教师评测服务等待 `wheels_ready`，校验所有 wheel SHA256
后在独立环境离线安装；收到 `assets_ready` 后执行本机 GPU/通信检查，
通过后自动开始 200 回合。传输日志为
`outputs/forcebench/scratch/migrate_teacher_4090_20261202/transfer.log`。

## 可独立检查 WebSocket 通路

CPU hold server 返回观测到的当前绝对位姿，只用于检查接口。它没有学习权重，输出
不计入模型成功率表。

```bash
# 终端 1
bash tools/forcebench/sim.sh "$PWD/tools/forcebench/hold_server.py" --port 18092 --chunk 5

# 终端 2；输出目录必须不存在。
bash tools/forcebench/sim.sh scripts/evaluation/inference_forcebench_vectorized.py \
  --task weight_sort --seed_start 300 --num_envs 2 --env_spacing 6 \
  --policy_host 127.0.0.1 --policy_port 18092 --policy_adapter openpi_ws \
  --execute_chunk 5 --max_steps 10 --save_images --save_rollouts \
  --output_dir "$PWD/outputs/forcebench/scratch/validation/ws-hold" \
  --headless --enable_cameras --device cuda:0
```

## 来源与结果记录

以官方 `docs/getting_started_main.md`、`configs/paper_protocol.json`、
`forcebench/policy_api.py`、`forcebench/tasks/weight_sort/{spec,outcome}.py` 为准。
本机验证完成后，报告保存在 `outputs/forcebench/scratch/validation/`，安装版本清单
保存在 `third_party/forcebench/.local/requirements-installed.txt`。保留检查输出与正式
评测输出的区分；旧 LIBERO 的成功率和这次 ForceBench 安装验证没有统计可比性。

已完成的独立预检查：官方相机/判定/策略接口/历史相关 53 个 CPU 测试通过；
当前教师 checkpoint 预处理回放真实 episode 0、1，共 914 帧，52 个抽查时刻的
全部观测张量与 dataloader 逐元素一致。结果见
`outputs/forcebench/scratch/preflight_20261202/offline_alignment.json`。
这些预检查不能替代尚需执行的 GPU 仿真验收。
