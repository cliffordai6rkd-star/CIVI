# CIVI · Training code

**Contact-Informed Visuomotor Interface: Learning Force–Vision Fusion in Image Space for Contact-Rich Manipulation**

[Paper](https://arxiv.org/abs/2612.13510) · [Results and citation](https://github.com/cliffordai6rkd-star/CIVI/blob/main/README.md) · [Weight Sort guide](tools/forcebench/README.md) · [中文介绍](https://github.com/cliffordai6rkd-star/CIVI/blob/main/documents/README.zh-CN.md) · [中文训练指南](docs/training.zh-CN.md)

CIVI learns a task-specific RGB renderer from the way an action-trained teacher responds to different loads. The renderer uses live force/torque history at deployment. A downstream policy trains or fine-tunes on the rendered images using its existing visual pathway.

This is the **`V` branch**. Run all commands from its root. The [default branch](https://github.com/cliffordai6rkd-star/CIVI) contains the benchmark and a different training entry point.

## Choose a renderer

| Experiment | `--renderer-mode` | Supervision | Contact-time edits |
| --- | --- | --- | --- |
| [ForceBench Weight Sort](tools/forcebench/README.md) · paper v2, Section 3.2 | `rgb-clip-only` | Full 256-D response, plus 0.1 × absolute context error | Full image, RGB clipped to [0, 1] |
| [LIBERO-FT](#libero-ft) · earlier implementation | `independent-mask` (default) | 32-D projection, absolute context, pixel loss | Separate response mask and bounded RGB residual |

Both modes bypass rendering outside contact. In `rgb-clip-only`, 0.08 scales the linear residual before clipping. Only the constrained mode treats 0.08 as a bound on each channel’s residual.

## Quick start

With Linux and Python 3.10, inspect the full-context configuration without installing the training dependencies.

```bash
git clone --depth 1 --branch V https://github.com/cliffordai6rkd-star/CIVI.git
cd CIVI
python train.py all --task forcebench_weight_sort \
  --dataset-config tools/forcebench/weight_sort.yaml \
  --data runs/weight_sort/data --baseline-out runs/weight_sort/baseline \
  --teacher-out runs/weight_sort/teacher --student-out runs/weight_sort/full \
  --renderer-mode rgb-clip-only --dry-run
```

`--dry-run` prints arguments and paths. It does not test whether the dataset, pretrained weights or GPU are available.

### Training environment

The [environment](conda_environment.yaml) targets Python 3.10, PyTorch 2.7.1, torchvision 0.22.1 and CUDA 12.8. Create it from the repository root so the editable install can find [setup.py](setup.py).

```bash
conda env create -f conda_environment.yaml
conda activate fdp
python train.py --help
```

- Use a CUDA GPU for training. Pass `--dino` a local Hugging Face model directory for DINOv3 ViT-B/16 with pretrained weights. The configuration files under `model/` do not include those weights.
- The ImageNet student uses torchvision ViT-B/16 `IMAGENET1K_V1`. Cache the weights or allow their download on first use.
- Supply trajectories separately. For a public dataset, start with the [Weight Sort walkthrough](tools/forcebench/README.md). For your own data, use the [two-camera HDF5 example](#custom-hdf5-data).
- Set explicit cache and output paths. Keep each dataset split, renderer mode and student run in its own directory. Several historical scripts use paths from the original lab machines.

## Custom HDF5 data

Copy [hdf5_two_camera.yaml](diffusion_policy/config/hdf5_two_camera.yaml) and map its fields to your recordings. Relative data paths resolve from the YAML directory.

| Fields | Expected input |
| --- | --- |
| `files`, `episode_group` | One episode per file at `/`, or a pattern such as `data/demo_*` |
| `cameras` | Exactly two aligned RGB streams. The loader resizes each view to 224 × 224. |
| `action_key`, `action_representation` | Synchronized actions with explicit semantics, e.g. `joint_position`, `ee_pose_delta` or `ee_pose_rpy_absolute` |
| `wrench` | Raw six-axis wrist measurements ordered Fx, Fy, Fz, Tx, Ty, Tz. Use newtons and newton-metres after scaling. |
| Timing and contact | Increasing source timestamps or an explicit fixed rate. Set the filter, force threshold and debounce for the sensor. |

Align the streams before loading. The loader filters each episode causally, computes the contact switch and builds a 20-sample wrench history. Supply unfiltered measurements. A vector of external joint torques cannot be substituted directly for a wrist wrench.

Split by complete episodes. Each split needs matching contact patterns across distinct episodes so that the renderer can pair the observed history with another history without crossing the train/validation boundary.

```bash
mkdir -p runs/my_task
cp diffusion_policy/config/hdf5_two_camera.yaml runs/my_task/dataset.yaml
# Edit runs/my_task/dataset.yaml and set DINO to your local weights directory.
export DINO=/path/to/dinov3-vitb16-pretrain-lvd1689m
run="$PWD/runs/my_task"
args=(--task my_task --dataset-config "$run/dataset.yaml"
      --data "$run/data" --baseline-out "$run/baseline"
      --teacher-out "$run/teacher" --student-out "$run/full"
      --renderer-mode rgb-clip-only --dino "$DINO" --gpu 0)
python train.py all "${args[@]}" --dry-run
```

After checking the paths, run `python train.py all "${args[@]}"` in the same Bash session. With a dataset YAML, `all` prepares the cache, trains an RGB baseline and teacher, fits RenderNet, renders the dataset and trains the DP student. The default constrained mode adds a separate `response-head` stage before `renderer`.

## LIBERO-FT

The aliases `k1`, `k4`, `k10` and `s3` identify prepared tasks. The paper reports K4 and K10. Supply a prepared cache containing `metadata.pt`, `raw_features.pt`, `auxiliary.pt` and `ready.json`. The `raw_rgb_source` recorded in `ready.json` must resolve on your host, or pass `--raw-rgb` explicitly. Raw demonstrations require preprocessing.

```bash
python train.py all --task k4 --data /path/to/k4/cache \
  --dino /path/to/dinov3-vitb16-pretrain-lvd1689m \
  --teacher-out runs/k4/teacher --student-out runs/k4/masked \
  --renderer-mode independent-mask --gpu 0 --dry-run
```

Without `--dataset-config`, `all` begins at the teacher stage and skips preparation and baseline training. The reported LIBERO-FT DP runs used 45 training and five validation demonstrations per task. See [the benchmark guide](https://github.com/cliffordai6rkd-star/CIVI/blob/main/documents/LIBERO-FT.md) for replay tools.

## Code map

| Stage | Source |
| --- | --- |
| CLI and stage order | [train.py](train.py) · [pipeline.py](diffusion_policy/training/pipeline.py) |
| Signals and data | [Wrench stream](diffusion_policy/common/wrench_stream.py) · [HDF5 loader](diffusion_policy/dataset/hdf5_dataset.py) · [Cache preparation](diffusion_policy/training/hdf5_data.py) |
| Action-supervised teacher | [Observation encoder](diffusion_policy/model/vision/force_aware_obs_encoder.py) · [Diffusion policy](diffusion_policy/policy/force_aware_diffusion_transformer_policy.py) |
| Paired response and renderer | [Response targets](diffusion_policy/training/response.py) · [Distillation loss](diffusion_policy/training/distill.py) · [RenderNet](diffusion_policy/model/vision/response_renderer.py) |
| Constrained mode only | [Response head training](diffusion_policy/training/response_head.py) · [Mask network](diffusion_policy/model/vision/independent_response_mask.py) |
| Downstream DP | [Rendered data](diffusion_policy/training/data.py) · [Policy training](diffusion_policy/training/policy.py) |
| π₀ and simulation | [Weight Sort scripts and external dependencies](tools/forcebench/README.md#other-policies-and-evaluation) |

### Tests

From the training environment, run the following focused checks.

```bash
python -m pytest -q tests/test_hdf5_mainline.py tests/test_wrench_filter_alignment.py \
  tests/test_force_aware_diffusion.py tests/test_student_early_stopping.py
```

The paper’s figures and BibTeX are on the [project overview](https://github.com/cliffordai6rkd-star/CIVI/blob/main/README.md#citation). The training code retains the upstream [license](LICENSE).
