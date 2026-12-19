# ForceBench · Weight Sort

[Training environment](../../README.md#training-environment) · [Paper v2](https://arxiv.org/html/2612.13510v2#S4) · [Dataset configuration](weight_sort.yaml)

Weight Sort asks the robot to lift a box and choose a bin based on its weight. This guide trains the **full 256-D CIVI renderer** and a Diffusion Policy student. Run commands in Bash from the root of the `V` checkout, with the `fdp` environment active.

## 1. Prepare the demonstrations

The converter expects the [ForceBench export](https://huggingface.co/datasets/hanxuan2003/ForceBench) at revision `f71f06cde9d0337fce67321ea1ec5c8f90097314`. Use only `tasks/weight_sort`. The export contains 200 episodes at 15 Hz. Install PyAV if it is missing.

```bash
python -m pip install av
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="hanxuan2003/ForceBench",
    repo_type="dataset",
    revision="f71f06cde9d0337fce67321ea1ec5c8f90097314",
    allow_patterns=["tasks/weight_sort/**"],
    local_dir="data/forcebench_weight_sort/source",
)
PY
```

If you already have the export, set `--source` to its `tasks/weight_sort` directory. It should contain `meta/info.json`, `data/chunk-000` and the `image` and `wrist_image` video streams under `videos/chunk-000`.

```bash
python tools/forcebench/convert_weight_sort.py \
  --source data/forcebench_weight_sort/source/tasks/weight_sort \
  --output data/forcebench_weight_sort/hdf5
```

The [converter](convert_weight_sort.py) checks frame counts, shapes, ordering and timestamps. It writes one HDF5 file per episode. To check decoding first, add `--episodes 1`, then run the complete command. The converter skips completed files with matching action shapes, so use a fresh destination if you change the source data.

[weight_sort.yaml](weight_sort.yaml) resolves the output directory relative to the YAML file. It specifies two RGB views, a six-axis wrist reaction, absolute TCP position and roll/pitch/yaw plus a gripper target, and a 0.15 N contact threshold with five-frame debounce. These settings are specific to this simulator.

## 2. Train the renderer and ImageNet DP

Set `DINO` to the directory containing the pretrained DINOv3 ViT-B/16 model. Use a new run directory for this configuration.

```bash
export DINO=/path/to/dinov3-vitb16-pretrain-lvd1689m
run="$PWD/runs/weight_sort"
args=(--task forcebench_weight_sort
      --dataset-config tools/forcebench/weight_sort.yaml
      --data "$run/data" --baseline-out "$run/baseline"
      --teacher-out "$run/teacher" --student-out "$run/full"
      --renderer-mode rgb-clip-only --dino "$DINO" --gpu 0)
python train.py all "${args[@]}" --dry-run
```

Review the printed configuration. The dry run only parses arguments. To train, use the same shell and run the following command.

```bash
python train.py all "${args[@]}"
```

You can also run one stage at a time with `python train.py <stage> "${args[@]}"`. The paths below are relative to `$run`.

| Stage | What to check |
| --- | --- |
| `prepare` | `data/ready.json` records the episode split and input mapping. Expect 180 training and 20 validation episodes for the complete export. |
| `baseline` | `baseline/best.pt` is the original-RGB DP-T baseline. |
| `teacher` | `teacher/best_native.ckpt` supplies the teacher for distillation. |
| `renderer` | `full/protocol.json` identifies `fullpatch_rgb_clip_only`. The selected renderer is `full/renderer/best.pt`. |
| `render-data` | `full/dp_data/` contains rendered data. `full/rendered_ready.json` records its source. |
| `student` | `full/dp/best.pt` is the DP trained on CIVI RGB. |

The full-context mode skips `response-head`. It matches the paired teacher response and adds 0.1 times the absolute context error. Keep this run separate from the earlier `independent-mask` mode.

## 3. Reuse the rendered data with DINOv3

To change the downstream visual backbone while keeping the same renderer and rendered images, point `--student-data` to the first run and write the new policy to a separate directory. Keep `full/renderer/best.pt` alongside `full/dp_data/` for cache validation.

```bash
python train.py student --task forcebench_weight_sort \
  --data "$run/data" --teacher-out "$run/teacher" \
  --renderer-mode rgb-clip-only --student-encoder dino \
  --student-data "$run/full/dp_data" --student-out "$run/dino" \
  --dino "$DINO" --gpu 0
```

## Other policies and evaluation

- **π₀ LoRA** uses [data preparation](prepare_weight_sort_pi0.py), [training](train_weight_sort_pi0.py) and [serving](pi0_matrix_server.py) scripts separate from `train.py`. They require a compatible ForceVLA/OpenPI checkout, JAX, Flax, base weights and local paths. Inspect these settings before running the scripts.
- **Closed-loop evaluation** requires an external ForceBench simulator and its own environment, policy servers, checkpoints and an experiment plan. See the [evaluation entry point](evaluate_matrix.py). The historical launchers and simulation notes refer to specific machines and earlier evaluation splits.
- **Published protocol** uses demonstrations from scenes 0–199, then tests on 200 held-out scenes 300–499 with policy seed 42. The π₀ checkpoints use 27,500 updates for RGB and 20,000 for CIVI.
