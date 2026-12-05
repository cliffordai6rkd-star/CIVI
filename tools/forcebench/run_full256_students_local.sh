#!/usr/bin/env bash
# New full256 renderer -> ImageNet civi-DP -> DINO civi-DP, one local GPU.
set -euo pipefail
cd /home/lcy/code/civi
run='/media/lcy/数据/data/civi/forcebench_weight_sort_20261202'
student="$run/student_teacher_b128_rgb_clip_only_20261204"
dino_student="$run/student_teacher_b128_rgb_clip_only_dino_20261205"
python_bin=/home/lcy/miniconda3/envs/fdp/bin/python
mkdir -p "$dino_student"
exec 9>"$run/gpu0.lock"
flock -n 9
if nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader,nounits | grep -q '[0-9]'; then
    echo 'Local GPU already has a compute process' >&2
    exit 1
fi
test -f "$student/renderer/selection.json"
test -f "$student/renderer/best.pt"
stage() { printf '%s\n' "$1" > "$student/student_queue.stage"; }
# Keep the renderer's directory as the logical parent for cache fingerprints.
# If old-cache cleanup has not happened, use enough free ext4 space for one
# encoder cache at a time, retaining both policy checkpoints on the data disk.
if ! test -e "$student/dp_data"; then
    free_bytes=$(df -B1 --output=avail "$run" | tail -n 1 | tr -d ' ')
    if (( free_bytes < 150 * 1024 * 1024 * 1024 )); then
        scratch=/home/lcy/.cache/civi/weight_sort_full256_20261205/dp_data
        mkdir -p "$scratch"
        free_bytes=$(df -B1 --output=avail "$scratch" | tail -n 1 | tr -d ' ')
        (( free_bytes > 85 * 1024 * 1024 * 1024 ))
        ln -s "$scratch" "$student/dp_data"
        printf '%s\n' 'Release only this run newly generated encoder features after each policy completes' > "$student/serial_feature_cache.txt"
    fi
fi
common=(--task forcebench_weight_sort --data "$run/data" --teacher-out "$run/teacher_b128_resume200k"
        --renderer-mode rgb-clip-only --gpu 0 --batch-size 32 --validation-batch-size 32
        --max-steps 200000 --validate-every 2000 --patience 20)
stage render_data
"$python_bin" -u train.py render-data "${common[@]}" --student-out "$student"
stage civi_imagenet_dp
"$python_bin" -u train.py student "${common[@]}" --student-out "$student" --student-encoder imagenet
if test -f "$student/serial_feature_cache.txt"; then
    test -f "$student/dp/complete.json"
    rm -f -- "$student/dp_data/imagenet_vit_b16_features.pt"
fi
stage civi_dino_dp
"$python_bin" -u train.py student "${common[@]}" --student-out "$dino_student" \
    --student-encoder dino --student-data "$student/dp_data"
if test -f "$student/serial_feature_cache.txt"; then
    test -f "$dino_student/dp/complete.json"
    rm -f -- "$student/dp_data/dino_rendered_features.pt"
fi
stage complete
