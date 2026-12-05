#!/usr/bin/env bash
set -euo pipefail
cd /home/lcy/code/civi
source_dir=/home/lcy/code/civi/data/forcebench_weight_sort/hdf5
run_dir='/media/lcy/数据/data/civi/forcebench_weight_sort_20261202'
python_bin=/home/lcy/miniconda3/envs/fdp/bin/python
while ! test -f "$source_dir/episode_000199.h5"; do
  if ! systemctl --user is-active --quiet civi-forcebench-weight-convert.service; then
    echo 'Conversion stopped before all 200 episodes were ready' >&2
    exit 1
  fi
  sleep 5
done
count=$(find "$source_dir" -maxdepth 1 -name 'episode_*.h5' | wc -l)
test "$count" -eq 200
mkdir -p "$run_dir"
common=(--task forcebench_weight_sort --dataset-config /home/lcy/code/civi/tools/forcebench/weight_sort.yaml
  --data "$run_dir/data" --teacher-out "$run_dir/teacher_b128_resume200k" --student-out "$run_dir/student_teacher_b128"
  --gpu 0 --max-steps 200000 --validate-every 2000 --batch-size 32 --patience 20)
for stage in prepare teacher response-head renderer render-data student; do
  printf '\nSTART %s %s\n' "$stage" "$(date -Is)"
  if [[ "$stage" == teacher ]]; then
    # Continue the full 200k checkpoint; validation batching/noise stays fixed.
    "$python_bin" -u train.py "$stage" "${common[@]}" \
      --batch-size 128 --validation-batch-size 32 --max-steps 1000000
  else
    "$python_bin" -u train.py "$stage" "${common[@]}"
  fi
done
