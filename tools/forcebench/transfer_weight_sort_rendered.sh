#!/usr/bin/env bash
set -euo pipefail
run='/media/lcy/数据/data/civi/forcebench_weight_sort_20261202'
remote=/home/djhpc/civi_forcebench_weight_sort_20261202
student="$run/student_teacher_b128"
while ! test -f "$student/rendered_ready.json"; do
  if ! systemctl --user is-active --quiet civi-forcebench-weight-local.service; then
    echo 'Local training stopped before rendering completed' >&2
    exit 1
  fi
  sleep 30
done
ssh_options=(-o ControlPath=none -o BatchMode=yes -o ConnectTimeout=15)
host=djhpc@100.97.6.30
ssh "${ssh_options[@]}" "$host" "mkdir -p $remote/rendered $remote/student_teacher_b128/dp_data $remote/student_teacher_b128/renderer $remote/student_teacher_b128/dp"
rsync -a --partial-dir=.rsync-partial -e 'ssh -o ControlPath=none -o BatchMode=yes' "$student/dp_data/fullpatch_rgb.pt" "$student/rendered_ready.json" "$host:$remote/rendered/"
local_hash=$(sha256sum "$student/dp_data/fullpatch_rgb.pt" | cut -d ' ' -f 1)
remote_hash=$(ssh "${ssh_options[@]}" "$host" "sha256sum $remote/rendered/fullpatch_rgb.pt" | cut -d ' ' -f 1)
test "$local_hash" = "$remote_hash"
rsync -a -e 'ssh -o ControlPath=none -o BatchMode=yes' "$student/dp_data/metadata.pt" "$student/dp_data/policy_encoder.json" "$host:$remote/student_teacher_b128/dp_data/"
rsync -a -e 'ssh -o ControlPath=none -o BatchMode=yes' "$student/renderer/best.pt" "$host:$remote/student_teacher_b128/renderer/"
ssh "${ssh_options[@]}" "$host" "ln -sfn $remote/rendered/fullpatch_rgb.pt $remote/student_teacher_b128/dp_data/fullpatch_rgb.pt && touch $remote/rendered_ready"
echo 'Rendered RGB transferred and verified'
while ! test -f "$student/dp/complete.json"; do
  if ! systemctl --user is-active --quiet civi-forcebench-weight-local.service; then
    echo 'Local student policy stopped before completion' >&2
    exit 1
  fi
  sleep 30
done
rsync -a -e 'ssh -o ControlPath=none -o BatchMode=yes' "$student/dp/best.pt" "$host:$remote/student_teacher_b128/dp/"
local_hash=$(sha256sum "$student/dp/best.pt" | cut -d ' ' -f 1)
remote_hash=$(ssh "${ssh_options[@]}" "$host" "sha256sum $remote/student_teacher_b128/dp/best.pt" | cut -d ' ' -f 1)
test "$local_hash" = "$remote_hash"
rsync -a -e 'ssh -o ControlPath=none -o BatchMode=yes' "$student/dp/complete.json" "$host:$remote/student_teacher_b128/dp/"
echo 'ImageNet student checkpoint transferred and verified'
