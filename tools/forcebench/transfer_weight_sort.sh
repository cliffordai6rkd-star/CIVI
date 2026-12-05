#!/usr/bin/env bash
set -euo pipefail
while systemctl --user is-active --quiet civi-forcebench-weight-download-direct.service; do sleep 5; done
if ! journalctl --user -u civi-forcebench-weight-download-direct.service --no-pager | grep -q 'VERIFIED 604 files'; then
  echo 'Source download did not complete checksum verification' >&2
  exit 1
fi
remote=/home/djhpc/civi_forcebench_weight_sort_20261202
rsync -a /home/lcy/code/civi/data/forcebench_weight_sort/source/tasks/ "100.97.6.30:$remote/source/tasks/"
ssh 100.97.6.30 "touch $remote/source_ready"
echo 'Source transferred and marked ready'
