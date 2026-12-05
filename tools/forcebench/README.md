# Weight Sort training

## Active deployment (2026-12-05)

The remote four-GPU queues now evaluate five completed baselines: GPU 0 runs
the **27,500-step raw pi0 continuation**; GPU 1 runs DINO DP, then the
contact-aware teacher; GPU 2 runs ImageNet DP-T; GPU 3 runs ImageNet DP-Force.
GPU 3 first repeats the previously aborted scene 314 as a separate regression.
The main evaluation still uses scenes 300–499, policy seed 42, 200 episodes
per method, DP execution chunk 8 and pi0 execution chunk 50, with the original
measured-opening auxiliary release. Previous civi checkpoints are outside
this deployment's evaluation scope.

Plan version 6 writes new results under
`experiments_8/evaluations_baselines_20261205_s300_499_seed42_pi027500`.
Old partial results are retained separately. The quintic retargeting fix
preserves valid initial velocity/acceleration that marginally exceed the
planner's internal 98% search margin; physical velocity, acceleration and
jerk limits are unchanged. The old deterministic failure and 10,000 retargets
passed CPU regression. Scene 314 is also checked in the live simulator before
the DP-Force full queue. pi0 serving now accepts `--checkpoint-step`; this
plan explicitly selects 27,500 rather than the historical default of 20,000.

Inference now advances wrench history and the raw AV1 keyframe state on every
control tick, but decodes and encodes visual features only when they will enter
the next prediction. DP retains the latest two observations for each 8-step
chunk; pi0 retains its image at each 50-step replanning tick. Codec parameters,
physics, action chunks and gripper handling are unchanged. The original and
optimized real DP/teacher weights returned bitwise-identical actions on the
recorded-input adapter replay; pi0's consumed RGB pixels also matched exactly.
The rollout-boundary deployment preserves previous results and archives code
hashes, completed batch boundaries and timing/equivalence evidence under
`audits/inference_speed_20261205` on the remote run, mirrored locally at
`outputs/forcebench/inference_speed_20261205`.

The new local renderer completed on December 5 at 07:21 after 177 epochs,
selecting epoch 176 (`context_response_mse=0.0234532282`). It retains contact
gating and RGB clipping, with full 256-dimensional response supervision,
without the residual bound, response mask, pixel loss or rank-32 projection.
Its output is `student_teacher_b128_rgb_clip_only_20261204` under the local
Weight Sort run directory. The local 5090 serial queue generates its rendered
RGB, trains frozen ImageNet ViT-B/16 civi-DP, then frozen DINOv3 civi-DP in
`student_teacher_b128_rgb_clip_only_dino_20261205`. Both policies retain the
180/20 episode split, batch 32, up to 200,000 steps, validation every 2,000
steps and patience 20. They share the same new rendered RGB.

```bash
bash tools/forcebench/run_full256_students_local.sh
systemctl --user status civi-weight-sort-full256-students
```

The launcher owns the local GPU for the whole serial chain. When the data
partition has insufficient space, it places this run's RGB/features under
`/home/lcy/.cache/civi/weight_sort_full256_20261205/dp_data` via a directory
symlink, and releases only the newly generated encoder feature cache after
its corresponding policy completes. It retains RGB, metadata and both policy
checkpoints. Historical-cache deletion candidates are recorded separately in
`outputs/forcebench/deployment_20261205/cleanup_candidates.json`; inspection
does not delete them.

The live table remains
`outputs/forcebench/full_retest_monitor/success_rates.csv`, now with five
methods. Its status follows the actual queue services and reports paused or
failed queues instead of always saying `evaluating`. Local student stage and
logs are `student_queue.stage` and `student_queue.log` in the new renderer
directory. All remote data and weights remain on the 4 TB `/home` disk.

## Dataset and historical setup

The isolated simulator checkout is `third_party/forcebench`. See
[SIMULATION.md](SIMULATION.md) for installation status, launch commands,
GPU validation and the observation/action contract. Training environments
are not changed by simulator setup.

This experiment uses the ForceBench training export at revision
`f71f06cde9d0337fce67321ea1ec5c8f90097314`. The 200 episodes are split by
episode with seed 61: 180 training and 20 validation. This is a new protocol,
not the paper's 200-training-episode setup.

The raw wrench is the 15 Hz joint-frame wrist reaction without gravity
compensation. This experiment applies the saved causal one-pole filter and a
0.15 N threshold with five-frame debounce. The threshold is a force gate,
not a ground-truth contact label. Actions retain absolute TCP xyz, roll-pitch-
yaw and gripper semantics. The pi0 and civi-pi0 policies also receive TCP
state; the current DP teacher and civi-DP do not, so differences between them
are not a controlled architecture-only comparison.

Local service: `civi-forcebench-weight-local`; log:
`journalctl --user -fu civi-forcebench-weight-local`.
It runs cache preparation, teacher, independent response head, renderer,
rendered RGB and civi-DP sequentially. The run is under
`/media/lcy/数据/data/civi/forcebench_weight_sort_20261202`.

The 4090 server uses `/home/djhpc/civi_forcebench_weight_sort_20261202`, on
the separate 4 TB `/home` filesystem. The pi0 baseline has completed 20,000
updates, with global batch 4 and validation for recording only. civi-pi0 has also completed the same update count and effective batch, after
resuming on two GPUs at step 5,000. Rendered RGB was transferred and hashed
before its training started. The old standalone two-GPU service is stopped.

The paper's pi0.5 candidate uses full fine-tuning, 10,000 steps and batch 32;
the present pi0 LoRA configuration is deliberately different.

Historically, the completed pi0 baseline switched from two to four GPUs at
5,000 updates, retaining its global batch size and optimizer state.
The original training loader does not checkpoint its shuffled iterator; a
resume restarts its sampling sequence, even though model, optimizer and step
are restored. The resumed run is therefore not bitwise identical to an
uninterrupted two-GPU run.

## pi0 LoRA continuation (2026-12-04)

**Resumed by user on 2026-12-04 after the 15:21 pause.** Training restores
the saved 20,000-step checkpoint on all four 4090s. The last log before the
pause showed 20,240, but those 240 updates had not been saved. Global batch
remains 32 and the final optimizer step remains 27,500. Evaluation queues
remain stopped and their automatic restart stays disabled. The local 5090
renderer continues independently.

The raw-RGB pi0 baseline now has a separate continuation run under
`/home/djhpc/civi_forcebench_weight_sort_20261202/pi0_lora_b32_27500`.
It restores the completed 20,000-step model and optimizer from `pi0/`,
uses all four 4090s and targets **global batch 32**, **7,500 additional
optimizer updates**, ending at cumulative step **27,500**. The accounting is
`20,000 * 4 + 7,500 * 32 = 320,000` sampled training examples, matching the
10,000-update, global-batch-32 budget in the
[released pi0 reference](https://github.com/forcebench-platform/ForceBench/blob/main/baselines/pi0/README.md).
This matches sample presentations only: the current LoRA configuration,
absolute-pose targets, original normalization and 180/20 split are retained.
With 82,233 training frames, the cumulative exposure increases from 0.973 to
3.891 equivalent frame epochs. Overlapping 50-action targets are not counted
as 50 independent training examples.

The cosine learning-rate schedule uses reference step
`2500 + optimizer_step - 20000`: about `2.3493e-5` at resumption and
`2.5e-6` at completion. This deliberately raises LR from the end of the old
20k schedule while restoring optimizer moments/counters; it is not equivalent
to uninterrupted training from scratch. Validation still logs held-out loss
without early stopping. Existing 20k checkpoints and evaluation records are
preserved; civi-pi0 is not part of this continuation.

The three-update memory check passed at direct global batch 32 (8 per GPU),
without gradient accumulation. Compute-only update time was approximately
1.95 seconds after compilation; data loading, validation and checkpointing
add time. Validation retains batch 4 and the original fixed-noise grouping.
Model step and both optimizer counters restored to 20,000, and the first
production update matched the smoke loss and gradient norm exactly.

Service `civi-forcebench-pi0-lora-b32-continue` runs this continuation after
the memory check. It owns all four
GPU locks. The eight-method evaluation queues pause during this job. The
original automatic resume-on-exit hook was disabled by the user's pause.
The prior table below describes those evaluation queues after they resume.
Logs and status are in the continuation directory (`batch32_smoke.log`,
`train.log`, `status.json`); local deployment sources are under
`outputs/forcebench/pi0_continuation_b32_20261204/`.

## Previous eight-method Weight Sort queue (2026-12-04, superseded by version 6)

Plan version 5 evaluates **official held-out environment seeds 300–499**,
with **policy RNG seed 42**, once per scene: **200 rollouts per method**.
Training and validation remain the original 180/20 split of episodes 0–199.
This matches the official evaluation scene range, not the paper's training
recipe: the present policies retain their existing architecture and weights.

The scope is ImageNet DP-T, DINO DP, ImageNet DP-Force, the contact-aware
teacher, both civi-DP encoders, pi0 and civi-pi0. All eight checkpoints are
already trained. The teacher is the same 198,000-step selected checkpoint;
the two pi0 policies use their fixed 20,000-step checkpoints. The civi methods
still use the original independent-mask renderer selected at epoch 166.
The new full256 renderer distillation continues separately on the 5090.

Each physical GPU owns one serial evaluation queue. Policy/RGB servers and
simulator are components of that single evaluation job. Queues are read from
`evaluation_queues` in `experiments_8/plan.json`.

| GPU | Serial order |
| --- | --- |
| Local 5090-0 | Continue full256 renderer distillation |
| 4090-0 | pi0 → civi-pi0 |
| 4090-1 | DINO DP → Contact-aware teacher |
| 4090-2 | ImageNet DP-T → ImageNet civi-DP |
| 4090-3 | ImageNet DP-Force → DINO civi-DP |

Results go to
`experiments_8/evaluations_scenes300_499_seed42_chunk8_pi050_original_release`.
Previous 0–199 results remain in their original directory; its plan, queue
logs and monitor snapshot are archived before switching protocols. They are
never included in the new table. The monitor now collects all eight methods
from the 4090 server and rejects scenes outside 300–499 or incomplete finals.

The local `civi-forcebench-retest-monitor` service refreshes
`outputs/forcebench/full_retest_monitor/success_rates.csv` and `progress.json`
once per minute. `results.json` appears only after all methods cover all 200
scenes. Paired method/baseline differences require both complete results.
Collection errors are recorded separately from the last successful snapshot.

Evaluation retains one environment per GPU, 60 Hz physics, 15 Hz control,
a 1,500-step limit and the user-confirmed original measured-opening gripper
behavior during the final eight settling frames. That auxiliary behavior can
release a box without a policy open command; results separately record
success occurring only during final settling. DP uses DDIM 8 and executes
all eight predicted actions. pi0 uses 10 flow steps and executes all 50
actions. Sensors are ingested every tick, including buffered-action ticks.
No gripper EMA is applied. Low scores trigger diagnostics, not changes to
seeds or the success predicate.

Live RGB follows causal AV1/yuv420p encode/decode and the saved preprocessing.
The online codec remains a recorded approximation because exact source
encoder build/CRF are unavailable. civi then applies the shared wrench
preprocessing and renderer, rounds to uint8 and supplies policy RGB.
Absolute RPY actions must never be clipped to [-1, 1].

The pi0/civi-pi0 server and saved-action replay tool support an optional
`--binary-gripper` diagnostic. It thresholds the physical, denormalized
gripper command after any optional EMA: `g >= 0` becomes `+1` (fully open),
and `g < 0` becomes `-1` (fully close). XYZ/RPY, chunk execution and the
measured gripper observation are unchanged. A binary target still moves
through the simulated gripper actuator; it does not overwrite finger states.
The default remains continuous. The 2026-12-04 scene-0 comparison uses the
same 240-stiffness diagnostic controller and original final-settle rule;
it is separate from the eight-method benchmark and does not change training
labels or checkpoints. Artifacts are under
`outputs/forcebench/binary_gripper_audit_20261204/`.
The fixed-action 180-step binary replay still missed the grasp. A live binary
rollout passed the original ForceBench predicate at step 282; continuous
control failed both in the original rollout and one fresh repeat. All three
initial robot states and joint angles match, but their initial RGB images do
not. This single-scene result therefore does not establish a causal success
gain. The binary rollout had not issued a policy open command when the
original predicate triggered; passing it is not evidence of policy-commanded
release. The production evaluation queues retain their existing protocol.

The 2026-12-04 pi0 audit is saved under
`outputs/forcebench/pi0_inference_audit_20261204/`. For each pi0 checkpoint,
eight recorded inputs from two episodes passed training/serving transform,
checkpoint normalization, physical action round-trip and 50-action queue
comparisons (maximum numerical differences below 1e-7). Twenty rendered
frames matched the cached civi training images with mean pixel error at most
0.0282/255 and no contact-gate mismatch. That renderer check deliberately
uses already decoded dataset RGB; it does not validate the live AV1 approximation.

Recorded expert actions replayed in the current simulator differ from the
dataset trajectories: TCP Z at the first close command differed by 14.25 mm
and 21.21 mm in the two probes. Changing the render interval to the collector
setting reproduced the first 120 replay states exactly, and the earlier reset
ablation did not remove the discrepancy. These are diagnostics, not policy
scores or a verified reconstruction of historical collection conditions.
The pinned dataset card explicitly identifies historical exports, warns of
differences from current public collection/evaluation tooling, and does not
provide an episode-index-to-environment-seed mapping. Current held-out scores
therefore establish behavior under this recorded runtime; they do not by
themselves reproduce the paper or isolate a method-level failure.

All remote data, weights and evaluation outputs remain on the 4 TB `/home`
data disk under `/home/djhpc/civi_forcebench_weight_sort_20261202`.
Services `civi-forcebench-matrix-gpu0` through `gpu3` run `matrix_queue.sh`;
queue stages and logs are in `experiments_8/queues` and `experiments_8/logs`.
CoM Sort (`rattle_sort`) training has not started. Its H.264 source requires
its own preprocessing review; Weight Sort AV1 settings cannot be copied blindly.

```bash
systemctl --user status civi-forcebench-matrix-gpu{0,1,2,3}
cat /home/djhpc/civi_forcebench_weight_sort_20261202/experiments_8/plan.json
```

## Renderer speed comparison (2026-12-02, historical benchmark)

Short benchmarks used the same frozen 198k teacher, epoch-41 renderer and
AdamW state, two cameras, counterfactual wrench donors, bf16 and global batch
12. Each configuration ran three measurements of 200 training updates and
30 validation batches, after warmup. The local teacher was briefly suspended
for the 5090 measurement and has resumed with its in-memory state intact.

| Configuration | Training seconds/update | Estimated minutes/epoch, including validation |
| --- | ---: | ---: |
| Local 1x5090 D v2 | 0.0984 | 6.87 |
| Server 1x4090 | 0.1483 | 10.35 |
| Server 4x4090, DDP, batch 3/GPU | 0.0738 | 5.16 |

Four 4090s provided 1.33x the throughput of the 5090, reducing estimated epoch
time by 24.9%. The sample contains 240 real training windows and 120 validation
windows. Epoch estimates scale to 47,634/5,297 windows and exclude startup,
checkpoint writes and full-cache preparation; this was not a full-epoch run.
The local estimate agrees with the previous approximately seven-minute epochs.

DDP gradients are weighted by each rank's active contact count before the
all-reduce, and clipping happens after reduction. An FP32 check with contact
counts `[6,6,6,5]` matched the serial objective: relative gradient L2 difference
0.0425%, cosine 0.99999991, loss difference approximately `3.73e-9`.
Frozen teacher and independent-mask weights remain frozen. This checks the
gradient calculation, not downstream success rates or bitwise identical training.

Recommendation: use four 4090s for the next renderer distillation, after the
teacher is selected. The production single-GPU queue has not been switched;
DDP checkpoint/resume, full validation and cache preparation must be integrated
before migration. The server already holds the source HDF5 episodes, so its
full feature cache can be rebuilt there instead of transferring the roughly
80 GB local RGB/feature cache. The benchmark-only driver is
`tools/forcebench/benchmark_distillation.py`; artifacts and comparison are in
`outputs/forcebench/scratch/distill_benchmark_20261202/` locally and
`/home/djhpc/civi_forcebench_weight_sort_20261202/distill_benchmark_20261202/`
on the server's data disk. No benchmark optimizer updates were saved into
the production teacher or student.
