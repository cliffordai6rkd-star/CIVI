"""Read per-job progress on the training host without loading any model."""
from collections import deque
import hashlib
import json
import sys
import subprocess

from experiment import MASKED, METHODS, OLD, REMOTE, TASKS, read, run_path


def chain_progress(task):
    base=REMOTE.parent/'civi_teacher_student_20261130/outputs'/task
    teacher=base/'fdp/runs'/OLD
    student=base/'student_full_patch/runs'/MASKED
    state=read(student/'status.json')['stage'] if (student/'status.json').is_file() else 'waiting_for_teacher'
    info=dict(teacher_step=latest_step(teacher/'training.jsonl'),teacher_complete=(teacher/'complete.json').is_file(),
              student_stage=state,student_step=latest_step(student/'dp/training.jsonl'),
              head_ready=(student/'response_head.pt').is_file(), renderer_ready=(student/'renderer/selection.json').is_file())
    history=student/'renderer/training.json'
    if history.is_file():
        info['renderer_epoch']=read(history)[-1]['epoch']
    return info


def latest_step(path):
    if not path.exists():
        return 0
    with path.open('rb') as f:
        size = f.seek(0,2)
        f.seek(max(0,size-4096))
        lines = deque(f.read().splitlines(),maxlen=3)
    for line in reversed(lines):
        try:
            return json.loads(line)['optimizer_step']
        except (ValueError, KeyError):
            pass
    return 0


if __name__ == '__main__':
    archived=set(sys.argv[1:])
    rows=[]
    for gpu,task in enumerate(TASKS):
        for method in METHODS:
            key=task+'__'+method
            out=run_path(REMOTE/'outputs',task,method)
            ready=(REMOTE/'data'/task/'features_ready.json').exists()
            state='training' if ready else 'encoding_rgb'
            unit=f"civi-imagenet-v1-{task.split('_')[0]}-{method}.service"
            if subprocess.run(['systemctl','--user','is-failed','--quiet',unit]).returncode == 0:
                state='failed'
            row=dict(task=task,method=method,gpu=gpu,state=state,optimizer_step=latest_step(out/'training.jsonl'))
            if method=='dp-t' and task!=TASKS[0]:
                row['chain']=chain_progress(task)
            if (out/'status.json').exists():
                status=read(out/'status.json')
                if 'best_step' in status:
                    row['best_step']=status['best_step']
                    row['val_action_mse']=status.get('best_validation',status.get('best_val_action_mse'))
            if (out/'complete.json').exists():
                selection=read(out/'complete.json')
                row.update(state='trained',optimizer_step=selection['optimizer_step'],best_step=selection['best_step'],
                           val_action_mse=selection['best_val_action_mse'])
                if key not in archived:
                    row['sha256']=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()
            rows.append(row)
    print(json.dumps(rows))
