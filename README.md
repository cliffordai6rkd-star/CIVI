<div align="center">

# CIVI

**Contact-Informed Visuomotor Interface: Learning Force–Vision Fusion in Image Space for Contact-Rich Manipulation**

Chenxi Liu<sup>1,*</sup> · Haorun Jia<sup>2,*</sup> · Guoshai Yang<sup>2</sup> · Feng Wang<sup>2,†</sup> · Chenyu Liu<sup>1,†</sup>

<sup>1</sup> Northwestern Polytechnical University &nbsp; <sup>2</sup> China University of Geosciences, Wuhan<br>
<sup>*</sup> Equal contribution &nbsp; <sup>†</sup> Corresponding authors

[**Paper**](https://arxiv.org/abs/2612.13510) · [PDF](https://arxiv.org/pdf/2612.13510v2) · [**Training guide**](docs/training.md) · [Weight Sort](tools/forcebench/README.md) · [中文](docs/README.zh-CN.md) · [BibTeX](#citation)

</div>

Two boxes can look identical and weigh different amounts. **CIVI learns how to encode the load a robot feels into the images its policy sees.** Within a task, a frozen renderer can serve different policies. Each policy trains or fine-tunes on the rendered images with its own visual encoder, architecture and action objective.

![Examples from Open Switch, Wipe Board and Peel Cucumber. RGB failures appear above successful CIVI rollouts.](docs/civi/experiment.png)

*Three xArm tasks, 20 trials per task and policy condition. With CIVI, average success rose from 51.7% to 71.7% for π₀ and from 23.3% to 41.7% for Diffusion Policy (DP). The images show example rollouts from Figure 4.*

## Get started

Start with the [training guide](docs/training.md) to choose a renderer and set up your environment. The [code map](docs/training.md#code-map) links each stage to its implementation.

Run this configuration check on Linux with Python 3.10. It prints the resolved options without loading weights or data, allocating a GPU, or starting training.

```bash
git clone --depth 1 https://github.com/cliffordai6rkd-star/CIVI.git
cd CIVI
python train.py all --task forcebench_weight_sort \
  --dataset-config tools/forcebench/weight_sort.yaml \
  --data runs/weight_sort/data --baseline-out runs/weight_sort/baseline \
  --teacher-out runs/weight_sort/teacher --student-out runs/weight_sort/full \
  --renderer-mode rgb-clip-only --dry-run
```

| Goal | Start here |
| --- | --- |
| Train the full 256-dimensional renderer and a DP student | [Weight Sort data, setup and training](tools/forcebench/README.md) |
| Use your own synchronized two-camera recordings | [HDF5 instructions](docs/training.md#custom-hdf5-data) · [YAML template](diffusion_policy/config/hdf5_two_camera.yaml) |
| Inspect the teacher and student | [Fusion](diffusion_policy/model/vision/force_aware_obs_encoder.py) · [Distillation](diffusion_policy/training/distill.py) · [RenderNet](diffusion_policy/model/vision/response_renderer.py) |
| Work with LIBERO-FT | [Training from a prepared cache](docs/training.md#libero-ft) · [Archived replay tools](https://github.com/cliffordai6rkd-star/CIVI/blob/c56ff01b279dca775e8c1877bbb258d12ccad60e/documents/LIBERO-FT.md) |

Training requires separate datasets and pretrained weights. The π₀ and closed-loop evaluation scripts also depend on external environments and local path configuration.

## How CIVI works

![CIVI Figure 3. An action-supervised teacher fuses vision and wrench history. RenderNet learns the teacher's paired feature response and supplies RGB to a downstream policy.](docs/civi/method.png)

1. **Learn which visual features respond to force.** Image tokens from a frozen DINOv3 backbone query a history of force and torque measurements through residual cross-attention. An action prediction loss trains the teacher to use the fused representation.
2. **Distill the change.** Keep the images and contact switches fixed, then substitute a wrench history from another episode. RenderNet learns to match the resulting change in the teacher’s features through a frozen visual encoder. An auxiliary loss anchors the features for the observed history.
3. **Reuse the renderer.** Freeze RenderNet and train the downstream policy on its RGB output. At deployment the renderer still needs **live contact measurements or estimates**. The policy receives the resulting images through its usual visual input. When the gate is off, the original RGB passes through unchanged.

<details>
<summary><strong>What do the rendered images look like?</strong></summary>

![Original and rendered side and wrist views on LIBERO-FT K4 and ForceBench Weight Sort.](docs/civi/simulation_rendering.png)

*Figure 5. The earlier LIBERO-FT renderer constrains the spatial extent and amplitude of its edits. The Weight Sort renderer can modify the entire image during contact. Its objective measures feature responses, so the visible changes can be large.*

</details>

## Results

These are the results reported in [arXiv v2, Tables 1–2](https://arxiv.org/html/2612.13510v2#S4). Arrows compare **original RGB → CIVI RGB** under the same task and policy family.

### Simulation

| Policy | LIBERO-FT K4 | LIBERO-FT K10 | ForceBench Weight Sort |
| --- | ---: | ---: | ---: |
| ImageNet DP-T | 43.33 → 77.33% | 93.33 → 94.00% | 7.00 → 36.50% |
| DINOv3 DP | 69.33 → 87.33% | 98.67 → 98.00% | 35.50 → 45.00% |
| π₀ | 68.00 → 79.33% | 94.67 → 94.00% | 44.50 → **79.00%** |

- **LIBERO-FT** used the earlier constrained renderer, with 50 initial states and three policy sampling seeds per condition. On K10, the final success count changed by only one rollout out of 150 for each policy.
- **Weight Sort** used the full-context renderer from Section 3.2. The two DP backbones shared rendered data. Evaluation used scenes 300–499 with one policy seed. The RGB and CIVI π₀ LoRA checkpoints had 27,500 and 20,000 updates, respectively.

### Real robot

| Policy | Wipe Board | Peel Cucumber | Open Switch | Mean success |
| --- | ---: | ---: | ---: | ---: |
| π₀ | 11 → 14 | 12 → 16 | 8 → 13 | 51.7 → **71.7%** |
| DP | 4 → 10 | 6 → 9 | 4 → 6 | 23.3 → **41.7%** |

Each task column counts successes out of 20 trials. For each task on the xArm, DP and π₀ shared one frozen renderer. This earlier implementation used external joint torques estimated by NEXT. The current HDF5 training example expects a six-axis wrist wrench.

## Citation

```bibtex
@misc{liu2026civi,
  title         = {Contact-Informed Visuomotor Interface: Learning Force-Vision Fusion in Image Space for Contact-Rich Manipulation},
  author        = {Chenxi Liu and Haorun Jia and Guoshai Yang and Feng Wang and Chenyu Liu},
  year          = {2026},
  eprint        = {2612.13510},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.13510}
}
```

The figures above are reproduced from [Figures 3–5 of CIVI v2](https://arxiv.org/html/2612.13510v2). We thank the authors of [Diffusion Policy](https://github.com/real-stanford/diffusion_policy), [LIBERO-FT](https://github.com/ygtxr1997/LIBERO-FT) and [ForceBench](https://github.com/forcebench-platform/ForceBench). See the [license](LICENSE) for the training code.
