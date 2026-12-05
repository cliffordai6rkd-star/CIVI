#!/usr/bin/env bash
set -euo pipefail
run=/home/djhpc/civi_forcebench_weight_sort_20261202/pi0
python_bin=/home/djhpc/miniconda3/envs/forcevla/bin/python
checkpoint="$run/weights/forcebench_weight_sort/pi0/5000"
echo 'Waiting for the completed 5000-step checkpoint and selection record.'
while :; do
  if test -f "$checkpoint/_CHECKPOINT_METADATA" && "$python_bin" -c \
    'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not any(x["optimizer_steps"] == 5000 for x in d["validation_history"]))' \
    "$run/selection.json"; then break; fi
  if ! systemctl --user is-active --quiet civi-forcebench-weight-pi0.service; then
    echo 'Two-card training stopped before the 5000 checkpoint; no switch made.' >&2
    exit 1
  fi
  sleep 5
done
systemctl --user stop civi-forcebench-weight-pi0.service
"$python_bin" - "$run/protocol.json" <<'PY'
import json,os,sys
p=sys.argv[1]
data=json.load(open(p))
data['fsdp_devices']=4
data['fsdp_history']=[{'start_step':0,'devices':2}, {'start_step':5000,'devices':4}]
with open(p+'.tmp','w') as f: json.dump(data,f,indent=2); f.write('\n')
os.replace(p+'.tmp',p)
PY
systemd-run --user --unit=civi-forcebench-weight-pi0-4gpu \
  --description='Resume Weight Sort pi0 LoRA on four GPUs' --collect \
  --setenv=CUDA_VISIBLE_DEVICES=0,1,2,3 --setenv=PI0_FSDP_DEVICES=4 \
  --setenv=XLA_PYTHON_CLIENT_PREALLOCATE=false --setenv=OMP_NUM_THREADS=2 \
  "$python_bin" -u "$run/train_weight_sort_pi0_4gpu.py"
echo 'Four-card job started; waiting for a restored update.'
for ((i=0; i<240; i++)); do
  if "$python_bin" -c 'import json,sys; d=json.load(open(sys.argv[1])); sys.exit(not (d.get("state")=="training" and d.get("optimizer_steps",0)>=5001 and len(d.get("gpus",[]))==4))' "$run/status.json"; then
    echo 'Four-card resumed update confirmed.'
    exit 0
  fi
  if ! systemctl --user is-active --quiet civi-forcebench-weight-pi0-4gpu.service; then
    echo 'Four-card resume failed; restoring the same checkpoint on two GPUs.' >&2
    "$python_bin" - "$run/protocol.json" <<'PY'
import json,os,sys
p=sys.argv[1]; d=json.load(open(p)); d['fsdp_devices']=2
d['fsdp_history'].append({'start_step':5000,'devices':2,'reason':'four-card resume failed'})
with open(p+'.tmp','w') as f: json.dump(d,f,indent=2); f.write('\n')
os.replace(p+'.tmp',p)
PY
    systemd-run --user --unit=civi-forcebench-weight-pi0-fallback \
      --description='Resume Weight Sort pi0 on two GPUs after four-card failure' --collect \
      --setenv=CUDA_VISIBLE_DEVICES=0,1 --setenv=XLA_PYTHON_CLIENT_PREALLOCATE=false \
      --setenv=OMP_NUM_THREADS=2 "$python_bin" -u "$run/train_weight_sort_pi0.py"
    exit 1
  fi
  sleep 5
done
echo 'Four-card job remains active but its first resumed update did not arrive in time.' >&2
exit 1
