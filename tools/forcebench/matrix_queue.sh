#!/usr/bin/env bash
# One process tree owns one physical GPU for each whole training/evaluation job.
set -euo pipefail
gpu="$1"
run=/home/djhpc/civi_forcebench_weight_sort_20261202
code="$run/experiments_8/code"
python_bin=/home/djhpc/miniconda3/envs/fdp/bin/python
dino=/home/djhpc/code/civi/model/model/dinov3-vitb16-pretrain-lvd1689m
export PYTHONPATH="$run/teacher_eval_4090/policy_deps:$code:$code/third_party/forcebench"
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export FORCEBENCH_ASSET_DIR="$run/teacher_eval_4090/code/third_party/forcebench/.local/assets-prepared"
mkdir -p "$run/experiments_8/queues"
exec 9>"$run/experiments_8/gpu${gpu}.lock"
flock 9
cd "$code"
stage() { printf '%s\n' "$1" > "$run/experiments_8/queues/gpu${gpu}.stage"; }
evaluate() {
  stage "evaluation:$1"
  while ! test -f "$run/experiments_8/evaluation_ready.json"; do sleep 20; done
  "$python_bin" -u tools/forcebench/evaluate_matrix.py --run "$run" --method "$1" --gpu "$gpu" --dino "$dino"
}
methods=$("$python_bin" - "$run/experiments_8/plan.json" "$gpu" <<'PY'
import json, sys
plan = json.load(open(sys.argv[1]))
for method in plan['evaluation_queues'][sys.argv[2]]:
    assert plan['methods'][method]['gpu'] == '4090-' + sys.argv[2]
    print(method)
PY
)
while IFS= read -r method; do
  evaluate "$method"
done <<< "$methods"
stage complete
