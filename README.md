# CIVI：当前教师—学生训练链

代码版本 **0.3.0**。当前 LIBERO 实验使用四任务、**45 条训练 / 5 条验证、按验证集早停**；也支持直接读取配置字段的 HDF5 真机数据。教师读取 DINOv3 特征和六维 wrench；学生有独立响应区域预测网络与 RGB RenderNet；最后的动作 DP 读取渲染 RGB，使用冻结的 ImageNet ViT-B/16。

## 当前模型和训练协议

| 部分 | 当前配置 |
| --- | --- |
| Contact-aware DP 教师 | 冻结 DINOv3 ViT-B/16 patch；两层 wrench LSTM、两层 image-query cross-attention；DiT 动作预测 |
| 输入 | 双相机 224×224、两帧视觉观察；每帧 20×6 wrench 历史，顺序 Fx/Fy/Fz/Tx/Ty/Tz；20 Hz、因果 8 Hz 低通 |
| 接触开关 | 力的 L2 范数阈值 8 N，进入/退出连续 5 帧；非接触旁路；无 phase 预测、mask curriculum 或 phase 重采样 |
| 独立响应头 | 自己的 CNN + GRU，读取 RGB 与 wrench；预测 14×14 响应，双线性上采样至 224×224；与 RenderNet 不共享网络 |
| 响应监督 | 同图像、同接触模式、不同 episode 的真实/替换 wrench 导致的教师 context 差异，经 rank-32 投影后的响应范数 |
| 响应归一化 | **训练集全局 p99**，验证集沿用；三个训练 donor 分别归一化、截断后取均值；逐图缩放仅用于可视化 |
| RenderNet | DINOv3 特征 + 冻结教师力编码器；每 patch 生成 16×16 RGB 残差，幅度上限 0.08；第一步起使用冻结独立响应掩码 |
| 蒸馏损失 | 配对 context 响应损失 + 0.1 × 绝对 context MSE + RGB 像素 MSE；真实/替换 wrench 分别预测掩码 |
| 最终 civi-DP | 渲染 RGB 量化至 uint8，再经冻结 `torchvision/vit_b_16/IMAGENET1K_V1` 提取 196 个 patch；动作 DP 本身不读取力 |
| 动作协议 | 7 维 OSC delta；horizon=9，预测 8 步；闭环每次执行 1 步；DDIM 8 步，去噪时 `clip_sample=False` |

渲染部分仍需要 wrench；“动作 DP 不读取力”仅指渲染之后的策略。ImageNet 是最后策略编码器的预训练来源，教师和 RenderNet 的视觉编码器仍为 DINOv3。

四任务 split seed=61，验证 episode 固定为 `[17, 19, 23, 36, 37]`。归一化统计、响应瓶颈只拟合训练集；donor 在各自训练/验证分区内选择，不跨分区。

| 参数 | 教师 / 最终动作 DP | 独立响应头 | RenderNet |
| --- | --- | --- | --- |
| batch / seed | 32 / 42 | 64 / 61 | 12 / 61 |
| 训练上限 | 200,000 optimizer steps | 24 epochs | 200 epochs |
| 学习率 | 1e-4，500 步 warmup + cosine | 1e-3 | 2e-4 |
| 验证 / 选权重 | 每 2,000 步，全验证轨迹物理动作 MSE，最优 EMA | 第 24 轮冻结并记录验证指标 | 每轮，验证 latent response MSE |
| 早停 | 连续 20 次验证不改善 | 固定 24 轮 | patience=15、min_delta=1e-4、min_epochs=12 |

## 环境和数据

```bash
cd /home/lcy/code/civi
conda activate fdp
python train.py --help
python train.py all --task k4 --dry-run
```

当前环境为 Python 3.10 / PyTorch 2.7 / torchvision 0.22。依赖见 [conda_environment.yaml](conda_environment.yaml) 与 [setup.py](setup.py)。DINO 默认路径为 `model/model/dinov3-vitb16-pretrain-lvd1689m`；ImageNet 权重使用 torchvision 缓存，首次使用时需已有缓存或可下载。

统一入口复用本轮准备好的 45/5 数据缓存，不依赖旧版 YAML 或实验输出目录中的 Python 脚本。`--data` 目录需要：

| 文件 | 内容 |
| --- | --- |
| `metadata.pt` | 固定窗口、episode、动作、train-only 归一化及完整教师/DiT 配置 |
| `raw_features.pt` | 原图冻结 DINO patch，键 `z` |
| `auxiliary.pt` | 每帧 wrench 历史与接触标签，键 `wrench` |
| `ready.json` | `raw_rgb_source` 指向包含 uint8 `rgb` 的缓存 |

跨机器使用 `--dino` 指定当地权重；RGB 路径不适用时用 `--raw-rgb /path/to/data.pt`。教师配置取自 `metadata.pt`。此入口负责训练，原始数据需先完成上述缓存准备。

## 真机 / 其他 HDF5 数据

复制 [hdf5_two_camera.yaml](diffusion_policy/config/hdf5_two_camera.yaml)，按实际 H5 修改 `files`、`episode_group`、`cameras`、`action_key`、`action_representation` 和 `wrench`。支持每文件一个 episode（`episode_group: /`），或文件内多组（例如 `data/demo_*`）。路径相对 YAML 所在目录解析。

**只读取配置的两个相机**，按相机别名排序固定顺序；其余相机不进入模型。图像支持 uint8 HWC、CHW 或 JPEG/PNG 字节，统一双线性缩放至 224×224。原始动作、wrench、两相机须已按同一观察时钟逐行对齐；不同长度会报错，不静默截断或插值。原始高频传感器/异步相机应先因果对齐。动作维数从数据读取，目前支持明确的 `joint_position` 或 `ee_pose_delta`，不自动推断动作语义、单位或做关节力矩到末端 wrench 的转换。

数据按整个 episode 划分，默认 split seed=61、验证占 10%（50 条时为 45/5）；也可用 `validation_episodes` 显式指定。`ready.json` 记录排序后的文件、episode group 与编号。动作/wrench 归一化只拟合训练集；教师、基线和学生共用这份划分和统计。各分区至少需两个具有匹配接触模式的 episode，才能构造跨 episode 的蒸馏 donor。

滤波链为：**原始六维 wrench → 通道/单位转换与去偏置 → 整条 episode 的因果一阶低通 → 接触防抖 → 20 帧历史 → 模型内的已保存归一化**。首个滤波值取首个测量，每个 episode 重置；历史不足 20 帧补零。`timestamps` 使用源时间戳的真实 dt，整数 ns 时间先做差再换算；`fixed_rate` 明确使用 `1/sample_hz`。不要在进入 dataloader 前再做一次相同滤波。真机须核对传感器单位、坐标系、频率和接触阈值，示例中的 20 Hz / 8 Hz / 8 N 是现有实验参考值。

`metadata.pt`、教师 `best.pt` / `best_native.ckpt`、响应头、RenderNet 和学生 checkpoint 保存 `metadata.observation_preprocessing`、normalizer、动作语义与裁剪范围。真机 `action_clip: null` 保留原始动作尺度；仿真 OSC 才使用 `[-1,1]`。这与去噪器的 `clip_sample=False` 是两项不同设置。

```bash
# 使用新的输出目录；预训练权重须在这台主机上准备好。
task=real_task
run=/path/to/experiments/real_task_v1
common=(--task "$task" --dataset-config /path/to/real_hdf5.yaml
        --data "$run/data" --baseline-out "$run/dp_t"
        --teacher-out "$run/teacher" --student-out "$run/student"
        --dino /path/to/dinov3-vitb16-pretrain-lvd1689m --gpu 0)

python train.py prepare "${common[@]}"
python train.py baseline "${common[@]}"      # 原图 -> 冻结 ImageNet patch -> DP-T
python train.py teacher "${common[@]}"       # 原图 DINO + wrench -> Contact-aware DP
python train.py response-head "${common[@]}" # 独立 CNN + GRU，24 轮后冻结
python train.py renderer "${common[@]}"      # 独立掩码约束下蒸馏 RenderNet
python train.py render-data "${common[@]}"   # 当前帧渲染、uint8 量化、历史复用
python train.py student "${common[@]}"       # 渲染 RGB -> 冻结 ImageNet patch -> DP
# 或从头自动依次执行以上阶段：
python train.py all "${common[@]}"
```

动作策略默认 batch=32、最多 20 万步、每 2,000 步验证、patience=20；`--batch-size`、`--max-steps`、`--validate-every`、`--patience` 可显式覆盖。小规模连通测试可以在**独立输出目录**使用 `--max-steps 2 --validate-every 1 --batch-size 2`，不要把测试权重作为正式权重。响应头与 RenderNet 的训练设置仍按上面的主线协议。

恢复在线预处理时直接读取 checkpoint，不另写默认滤波参数：

```python
from diffusion_policy.common.observation_stream import CheckpointObservationStream

stream = CheckpointObservationStream("/path/to/teacher/best.pt")
stream.reset()  # 每个 episode 开始时执行
obs = stream.step({"side": side_rgb, "wrist": wrist_rgb}, raw_wrench, timestamp_ns)
# obs: 两帧双相机、[1,2,20,6] 已滤波物理量 wrench、因果 contact_phase。
# 接下来由教师/渲染器的已保存 normalizer 处理；不要再滤波或手工归一化。
```

`CheckpointObservationStream` 也可读取响应头、RenderNet 和最终 DP 的 `.pt`。如使用含 OmegaConf 的 `best_native.ckpt`，先用项目的 `load_checkpoint_payload` 读取，再将 payload 字典传入。整个 civi 系统的渲染部分依然需要实测 wrench，最终 ImageNet 动作 DP 才是纯 RGB 输入。

数据与结构检查（无需下载预训练权重）：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q \
  tests/test_hdf5_mainline.py tests/test_wrench_filter_alignment.py \
  tests/test_force_aware_diffusion.py tests/test_student_early_stopping.py
```

## LIBERO 本机训练命令

| `--task` | 完整任务名 | 默认 `--data`（相对仓库） |
| --- | --- | --- |
| `k4` | `k4_close_bottom_open_top` | `data/outputs/2026.11.30/k4_teacher_student_holdout45/data` |
| `k1` | `k1_open_top_put_bowl` | `data/outputs/2026.11.30/fourtask_teacher_student_holdout45/jobs/k1_open_top_put_bowl/data` |
| `k10` | `k10_close_put_blackbowl` | `data/outputs/2026.11.30/fourtask_teacher_student_holdout45/jobs/k10_close_put_blackbowl/data` |
| `s3` | `s3_pick_book_place_leftcaddy` | `data/outputs/2026.11.30/fourtask_teacher_student_holdout45/jobs/s3_pick_book_place_leftcaddy/data` |

依次完成教师、响应头、RenderNet、渲染数据、动作 DP：

```bash
python train.py all --task k4 --gpu 0
# 其他任务将 k4 替换成 k1、k10 或 s3；也支持完整任务名。
```

分阶段训练：

```bash
python train.py teacher       --task k4 --gpu 0
python train.py response-head --task k4 --gpu 0
python train.py renderer      --task k4 --gpu 0
python train.py render-data   --task k4 --gpu 0
python train.py student       --task k4 --gpu 0
```

`response-head` 读取教师 `best_native.ckpt`；`renderer` 读取冻结的 `response_head.pt`；`render-data` 使用 `renderer/best.pt`，每帧按当前观察位置渲染一次并在历史窗口复用；`student` 缓存渲染 RGB 的 ImageNet 特征后训练动作 DP。

默认输出位于 `libero_ft_model/<完整任务名>/`：

```text
fdp/runs/20261130_holdout45_patience20_v1/
  best_native.ckpt             # 蒸馏/教师推理使用的最优 EMA
  best.pt / latest.pt          # 最优权重 / 可续训状态
  protocol.json / validation.jsonl / status.json / complete.json
student_full_patch/runs/20261130_holdout45_independent_mask_v1/
  response_head.pt / mask_fit.json
  cache/latent/bottleneck.pt
  renderer/best.pt / latest.pt / selection.json
  dp_data/                    # 渲染 RGB、ImageNet 特征及相同 45/5 元数据
  dp/best.pt / latest.pt / complete.json
```

重复同一命令读取 `latest.pt` 续训，已完成阶段按完成标记跳过。教师/动作 DP 恢复 optimizer、EMA、随机数、早停计数；RenderNet 恢复 optimizer、随机数、早停状态。响应头若尚未写出完成权重，则重新执行 24 轮。教师/动作 DP 收到 SIGTERM 会在当前更新后保存；RenderNet 每轮保存。

默认路径对应正在运行的实验，**不要与既有队列同时向相同目录启动第二个训练进程**。另开实验须给出新的 `--teacher-out` 和 `--student-out`；复用教师则保留 `--teacher-out`，从 `response-head` 开始。

## 4090 服务器命令

仓库位于 `/home/djhpc/code/civi`，数据与运行权重在仓库外。以 K1 为例：

```bash
cd /home/djhpc/code/civi
conda activate fdp
task=k1_open_top_put_bowl
chain=/home/djhpc/civi_teacher_student_20261130
train_args=(
  --task "$task"
  --data "$chain/jobs/$task/data"
  --teacher-out "$chain/outputs/$task/fdp/runs/20261130_holdout45_patience20_v1"
  --student-out "$chain/outputs/$task/student_full_patch/runs/20261130_holdout45_independent_mask_v1"
  --dino /home/djhpc/code/civi/model/model/dinov3-vitb16-pretrain-lvd1689m
  --gpu 0
)

python train.py all "${train_args[@]}" --dry-run
python train.py teacher "${train_args[@]}"
python train.py response-head "${train_args[@]}"
python train.py renderer "${train_args[@]}"
python train.py render-data "${train_args[@]}"
python train.py student "${train_args[@]}"
# 或 python train.py all "${train_args[@]}" 顺序执行整条链。
```

K10、S3 将 `task` 替换为完整任务名，`--gpu` 按空闲卡调整。这些是手动训练/续训命令，运行中的 5090/4090 调度继续使用既有队列。

## 调度与测评

2026-12-02 新增待做实验：[K4 独立响应掩码版 DINO DP](tools/imagenet_baselines/pending_experiments.json)。待 4090 空卡后，复用已有教师、独立响应头及掩码版 RenderNet，在对应渲染 RGB 上从头训练 DINO 动作 DP，再做同协议 150 回合评测。当前仅记录待办，尚未启动或设置自动调度。

本轮保留四任务的教师、ImageNet DP-T、ImageNet DP-Force 和 civi-DP。DP-T 使用原图 ImageNet patch；DP-Force 使用原图 ImageNet CLS + wrench。调度在 [tools/imagenet_baselines](tools/imagenet_baselines)，日期路径对应当前部署。

本机 5090 测评已归档模型，最多并行 4 组。每组为 50 个初始状态 × 3 个策略随机种子（130000、130001、130002），DDIM 8 步。2026-12-01 修正环境随机化：`env_seed` 为基础种子，每回合实际环境种子为 `(env_seed + initial_state_id) % 2**32`，默认 130000–130049；三个策略种子和各方法复用相同的场景。这样静态柜体、笔筒的位置也随初始状态变化，分片及断点恢复不改变场景。协议标识为 `libero_fixture_reset_envseed_per_state_v2`；旧版固定环境种子的结果保留为历史，不能与 v2 混合汇总或断点续测。远端断联时继续本机测评，并在进度表标明远端训练状态的最后同步时间。

```bash
python tools/imagenet_baselines/evaluate_queue.py --evaluate-ready
# 本次先复测四任务的 ImageNet DP-T：
python tools/imagenet_baselines/evaluate_queue.py --evaluate-ready --methods dp-t
```

该队列由 `civi-four-methods-5090.service` 管理，运行中无需重复启动。进度表为 `data/outputs/2026.11.30/imagenet_baselines_holdout45/success_rates.md`。

已完成模型的单独测评入口（本机 5090）：

```bash
python tools/imagenet_baselines/evaluate_completed.py --task k4 --method civi-dp
```

此命令使用与统一队列相同的权重和 150 次测评协议，可从已有 rollout 继续；结果自动写回实时表格并被统一队列复用。

## 源码与检查

- [pipeline.py](diffusion_policy/training/pipeline.py)：统一入口与阶段衔接。
- [policy.py](diffusion_policy/training/policy.py)、[policy_models.py](diffusion_policy/training/policy_models.py)：教师/动作 DP、EMA、验证、续训。
- [response_head.py](diffusion_policy/training/response_head.py)、[independent_response_mask.py](diffusion_policy/model/vision/independent_response_mask.py)：独立响应目标与预测头。
- [distill.py](diffusion_policy/training/distill.py)、[response_renderer.py](diffusion_policy/model/vision/response_renderer.py)：当前 RenderNet 与蒸馏。
- [data.py](diffusion_policy/training/data.py)、[imagenet_features.py](diffusion_policy/training/imagenet_features.py)：渲染数据与策略特征。
- [visualize_k4_render.py](tools/visualize_k4_render.py)、[visualize_k4_response_normalization.py](tools/visualize_k4_response_normalization.py)：K4 可视化，输出至 `libero_ft_model/k4_close_bottom_open_top/civi_data/`。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest -q
```

旧教师/学生入口、YAML、phase/多分支学生及专用测试已移出工作源码；通用力处理、数据、模型及推理测试保留。历史权重、数据、研究记录保留；日期输出目录和远端 vendor 中的已部署运行快照不随源码整理修改。

本机旧源码备份：`/home/lcy/code/civi_code_archive/20261130_current_version_cleanup`。远端同步前备份位于 `/home/djhpc/code/civi_code_archive/`，包含同步前未提交改动。
