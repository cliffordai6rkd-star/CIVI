#!/usr/bin/env bash
set -euo pipefail
run=/home/djhpc/civi_forcebench_weight_sort_20261202
python_bin=/home/djhpc/miniconda3/envs/forcevla/bin/python
while ! test -f "$run/source_ready"; do sleep 5; done
echo "START converting $(date -Is)"
"$python_bin" -u "$run/convert_weight_sort.py" --source "$run/source/tasks/weight_sort" --output "$run/hdf5"
mkdir -p "$run/pi0"
cp "$run/train_weight_sort_pi0.py" "$run/pi0/train_weight_sort_pi0.py"
cp "$run/prepare_weight_sort_pi0.py" "$run/pi0/prepare_weight_sort_pi0.py"
"$python_bin" -u "$run/pi0/prepare_weight_sort_pi0.py"
export CUDA_VISIBLE_DEVICES=0,1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMP_NUM_THREADS=2
"$python_bin" -u "$run/pi0/train_weight_sort_pi0.py" --verify-data
exec "$python_bin" -u "$run/pi0/train_weight_sort_pi0.py"
