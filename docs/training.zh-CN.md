# CIVI 训练指南

[论文 v2](https://arxiv.org/html/2612.13510v2) · [中文项目介绍](https://github.com/cliffordai6rkd-star/CIVI/blob/main/documents/README.zh-CN.md) · [代码导航](../README.md#code-map) · [Weight Sort 数据下载与转换](../tools/forcebench/README.md)

本指南面向 `V` 分支，在仓库根目录运行以下 Bash 命令。主入口 `train.py` 负责教师、渲染器和下游 Diffusion Policy 训练。π₀、模拟器和真实机器人部署需要各自的运行环境。

## 选择实验

| 目标 | 需要准备 | 渲染器 |
| --- | --- | --- |
| ForceBench Weight Sort | 200 条双相机示范，先转为 HDF5 | `rgb-clip-only`，直接匹配 256 维特征响应 |
| LIBERO-FT K4、K10 | 已构建的任务缓存 | `independent-mask`，独立掩码与 32 维响应投影 |
| 自有双相机数据 | 原始六维腕部力与力矩、动作、两路图像和采样时钟 | 根据需求选择，分开保存训练目录 |

只在接触时渲染。`rgb-clip-only` 用 0.08 缩放残差，再将输出裁剪到 [0, 1]。默认的 `independent-mask` 还限制每个通道的残差幅值。两种模式均需要在线力觉输入，替换历史仅用于蒸馏。

## 环境

在 Linux 上使用 Python 3.10，训练需要支持 CUDA 的 GPU。按[环境文件](../conda_environment.yaml)安装 PyTorch 2.7.1 与 torchvision 0.22.1。准备本地 DINOv3 ViT-B/16 权重目录。ImageNet 学生会读取 torchvision 的预训练权重缓存，首次使用时需要网络或预先缓存。

```bash
conda env create -f conda_environment.yaml
conda activate fdp
python train.py --help
```

## 使用自有 HDF5 数据

将[模板](../diffusion_policy/config/hdf5_two_camera.yaml)复制到实验目录。`files` 相对 YAML 文件解析。每个文件可含一条轨迹，也可通过 `episode_group` 指定多条轨迹所在的组。

- 设置两个相机字段、图像通道顺序、动作字段与动作表示。逐行对齐图像、动作、力觉与时间戳，避免用未来数据填补缺帧。
- `wrench` 依次对应 Fx、Fy、Fz、Tx、Ty、Tz。转换到 N 和 N·m 后再扣除偏置。关节外力矩不能直接当作腕部六维力觉使用。
- 加载器按轨迹执行因果低通滤波、接触防抖和 20 帧历史构建。输入原始测量值，避免重复滤波。按实际传感器设置频率和接触阈值。
- 按完整轨迹划分训练集和验证集。每个分区内都需要来自不同轨迹且接触模式匹配的片段，才能构造成对监督。

```bash
mkdir -p runs/my_task
cp diffusion_policy/config/hdf5_two_camera.yaml runs/my_task/dataset.yaml
# 修改 dataset.yaml，将下方路径替换为本地权重目录
export DINO=/path/to/dinov3-vitb16-pretrain-lvd1689m
run="$PWD/runs/my_task"
args=(--task my_task --dataset-config "$run/dataset.yaml"
      --data "$run/data" --baseline-out "$run/baseline"
      --teacher-out "$run/teacher" --student-out "$run/full"
      --renderer-mode rgb-clip-only --dino "$DINO" --gpu 0)
python train.py all "${args[@]}" --dry-run
```

`--dry-run` 只检查参数解析与路径。确认数据与权重就绪后，在同一终端运行 `python train.py all "${args[@]}"`，或者按顺序执行各阶段。

| 阶段 | 内容 | 主要产物，相对于 `$run` |
| --- | --- | --- |
| `prepare` | 数据划分、相机和力觉预处理 | `data/ready.json`、`data/metadata.pt` |
| `baseline` | 原始 RGB 的 DP-T 基线 | `baseline/best.pt` |
| `teacher` | 动作监督的力觉与视觉融合 | `teacher/best_native.ckpt` |
| `renderer` | 配对响应蒸馏 | `full/renderer/best.pt` |
| `render-data` | 缓存渲染后的图像 | `full/dp_data/` |
| `student` | 用渲染图像训练 DP | `full/dp/best.pt` |

切换到 `independent-mask` 时使用新的 `--student-out` 目录，`all` 会在教师与渲染器之间增加 `response-head` 阶段。复用同一渲染器训练 DINOv3 学生时，参见[跨编码器复用示例](../tools/forcebench/README.md#3-reuse-the-rendered-data-with-dinov3)。

## LIBERO-FT

[仿真回放工具](https://github.com/cliffordai6rkd-star/CIVI/blob/main/documents/LIBERO-FT.md)保存在 `main`。训练仍在 `V` 分支运行。`k4` 等别名只指定任务，数据需自行准备。预构建缓存应包含 `metadata.pt`、`raw_features.pt`、`auxiliary.pt`、`ready.json`。移动缓存后，如 `raw_rgb_source` 失效，使用 `--raw-rgb` 指向新的 RGB 缓存文件。

```bash
python train.py all --task k4 --data /path/to/k4/cache \
  --dino /path/to/dinov3-vitb16-pretrain-lvd1689m \
  --teacher-out runs/k4/teacher --student-out runs/k4/masked \
  --renderer-mode independent-mask --gpu 0 --dry-run
```

未提供 `--dataset-config` 时，`all` 从 `teacher` 开始，跳过 `prepare` 和 `baseline`。论文的 LIBERO-FT DP 实验每个任务使用 45 条训练示范和 5 条验证示范。
