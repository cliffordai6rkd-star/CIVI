# CIVI · 接触感知视觉运动接口

**Contact-Informed Visuomotor Interface: Learning Force–Vision Fusion in Image Space for Contact-Rich Manipulation**

Chenxi Liu<sup>1,*</sup> · Haorun Jia<sup>2,*</sup> · Guoshai Yang<sup>2</sup> · Feng Wang<sup>2,†</sup> · Chenyu Liu<sup>1,†</sup>

<sup>1</sup> 西北工业大学　<sup>2</sup> 中国地质大学（武汉）　<sup>*</sup> 共同第一作者　<sup>†</sup> 通讯作者

[English](../README.md) · [论文 v2](https://arxiv.org/html/2612.13510v2) · [训练入口](../train.py) · [中文训练指南](training.zh-CN.md) · [Weight Sort 指南](../tools/forcebench/README.md) · [引用](../README.md#citation)

两个外观相同的箱子，提起来才知道哪个更重。CIVI 把机器人感受到的力和力矩编码进 RGB 图像。在同一任务中，可以冻结训练好的渲染器，让不同策略在渲染图像上训练或微调，保留各自的视觉编码器、网络结构与动作学习目标。

![拨动开关、擦白板和削黄瓜。上排为原始 RGB 失败样例，下排为使用 CIVI 后的成功样例。](civi/experiment.png)

## 从哪里开始

训练前，请按[中文训练指南](training.zh-CN.md)准备运行环境、数据和预训练权重。

在 Linux 和 Python 3.10 环境下，可以先检查 Weight Sort 的配置。`--dry-run` 只打印参数和路径，不读数据或权重，也不会启动训练。

```bash
git clone --depth 1 https://github.com/cliffordai6rkd-star/CIVI.git
cd CIVI
python train.py all --task forcebench_weight_sort \
  --dataset-config tools/forcebench/weight_sort.yaml \
  --data runs/weight_sort/data --baseline-out runs/weight_sort/baseline \
  --teacher-out runs/weight_sort/teacher --student-out runs/weight_sort/full \
  --renderer-mode rgb-clip-only --dry-run
```

- **Weight Sort** 使用 `rgb-clip-only`。渲染器匹配完整的 256 维特征响应，接触时允许修改整幅图像。详见[数据转换与训练步骤](../tools/forcebench/README.md)。
- **LIBERO-FT** 使用早期受约束的 `independent-mask` 版本，也是命令行默认值。它单独训练响应掩码，使用 32 维响应投影，并限制像素残差。详见[缓存与训练说明](training.zh-CN.md#libero-ft)。
- **自有双相机数据** 可按 [HDF5 模板](../diffusion_policy/config/hdf5_two_camera.yaml) 配置相机、动作和原始六维腕部力与力矩。真机论文实验使用的是早期 NEXT 关节外力矩估计版本，不能把关节力矩直接填入六维腕力字段。

## 方法

![CIVI 论文图 3。动作监督训练教师，成对响应蒸馏训练图像渲染器，冻结后供下游视觉策略使用。](civi/method.png)

1. **动作监督学习力觉与视觉的融合。** 教师以冻结的 DINOv3 图像 token 为查询，通过残差交叉注意力读取历史力和力矩。动作预测损失让教师学习每个图像 token 应如何随受力状态变化。
2. **把特征变化蒸馏到像素空间。** 固定图像与接触开关，将当前力觉历史替换成另一条轨迹中的匹配片段，计算两次教师输出的特征差。RenderNet 学习在 RGB 图像中复现这个差异，同时约束真实力觉历史下的绝对特征。
3. **冻结并复用渲染器。** 部署时，渲染器仍需在线力觉测量或估计值。下游策略通过原有视觉输入读取渲染后的 RGB，无需额外的原始力觉输入。未接触时，渲染器原样输出输入图像。

<details>
<summary>查看两种渲染器的侧视和腕部相机图像</summary>

![上排 K4 使用受约束的残差，下排 Weight Sort 使用全图残差。](civi/simulation_rendering.png)

论文图 5 展示同一时刻的原图和渲染图。Weight Sort 的全图渲染器只在输出端裁剪 RGB 取值范围，接触时允许产生较大的颜色和纹理变化。

</details>

## 论文结果

下表来自 [arXiv v2 第 4 节](https://arxiv.org/html/2612.13510v2#S4)，箭头表示原始 RGB → CIVI RGB。

### 仿真成功率

| 策略 | LIBERO-FT K4 | LIBERO-FT K10 | ForceBench Weight Sort |
| --- | ---: | ---: | ---: |
| ImageNet DP-T | 43.33 → 77.33% | 93.33 → 94.00% | 7.00 → 36.50% |
| DINOv3 DP | 69.33 → 87.33% | 98.67 → 98.00% | 35.50 → 45.00% |
| π₀ | 68.00 → 79.33% | 94.67 → 94.00% | 44.50 → **79.00%** |

LIBERO-FT 每组使用 50 个初始状态和 3 个策略采样种子，共 150 次评测。K10 三组策略的最终成功次数都只相差一次。Weight Sort 使用场景 300–499 和一个策略种子，两种 DP 视觉编码器共用渲染数据。原始 RGB 与 CIVI 的 π₀ LoRA 检查点分别训练了 27,500 和 20,000 步。

### xArm 真机成功次数

| 策略 | 擦白板 | 削黄瓜 | 拨动开关 | 平均成功率 |
| --- | ---: | ---: | ---: | ---: |
| π₀ | 11 → 14 | 12 → 16 | 8 → 13 | 51.7 → **71.7%** |
| DP | 4 → 10 | 6 → 9 | 4 → 6 | 23.3 → **41.7%** |

每个任务、每种策略、每种输入条件各测试 20 次。每个任务内，DP 与 π₀ 共用同一个冻结渲染器。三项任务合计，π₀ 多成功 12 次，DP 多成功 11 次，分别提高 20.0 和 18.3 个百分点。
