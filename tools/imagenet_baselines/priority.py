"""The four retained methods, their checkpoint locations, and the all-training barrier."""
from experiment import BASE, ENCODER, MASKED, METHODS, OLD, REMOTE, REPO, TASKS, read, run_path, write, EVALUATION_PROTOCOL
import fcntl
import os
import sys
import time

sys.path[:0] = [str(BASE.parent/'k4_teacher_student_holdout45'), str(BASE)]
from local_evaluation_queue import TRAINING_FILES, archive_ready
from run_pipeline import evaluate

LOCAL = REPO/'libero_ft_model'
CHAIN = REMOTE.parent/'civi_teacher_student_20261130/outputs'
RETAINED = ('teacher', *METHODS, 'civi-dp')
ALL = [(task,method) for method in RETAINED for task in TASKS]

def root(parent, task, method):
    if method in METHODS:
        return run_path(parent,task,method)
    if method=='teacher':
        return parent/task/'fdp/runs'/OLD
    return parent/task/'student_full_patch/runs'/MASKED

def policy_out(task,method):
    directory=root(LOCAL,task,method)
    return directory/'dp' if method=='civi-dp' else directory

def collect_chains():
    specs=[]
    for task in TASKS[1:]:
        for method in ('teacher','civi-dp'):
            dest=root(LOCAL,task,method)
            if method=='civi-dp' and (dest/'local_owner.json').is_file():
                continue
            remote=root(CHAIN,task,method)
            if method=='teacher':
                marker='complete.json'
                weights=('best_native.ckpt',)
                files=TRAINING_FILES
            else:
                marker='dp/complete.json'
                weights=('dp/best.pt','renderer/best.pt','response_head.pt')
                files=tuple('dp/'+f for f in TRAINING_FILES)+('protocol.json','renderer/selection.json','renderer/training.json')
            specs.append((task, method,remote,dest,marker,weights,files))
    archive_ready(specs)

def is_trained(task,method):
    out=policy_out(task,method)
    directory=root(LOCAL,task,method)
    remote=(method in METHODS or task!=TASKS[0])
    if remote and not ((directory/'archived_from_4090.json').is_file() or (method=='civi-dp' and (directory/'local_owner.json').is_file())):
        return False
    weights='best_native.ckpt' if method=='teacher' else 'best.pt'
    if not (out/'complete.json').is_file() or not (out/weights).is_file():
        return False
    if method=='civi-dp' and not (directory/'renderer/best.pt').is_file():
        return False
    if method!='teacher' and read(out/'protocol.json')['policy_visual_encoder']!=ENCODER:
        raise ValueError(f'Encoder differs for {task} / {method}')
    return True

def evaluate_chain(task,method):
    student=root(LOCAL,task,'civi-dp')
    out=policy_out(task,method)
    with (out/'evaluation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        marker=out/'evaluation_live.json'
        write(marker,dict(state='running',pid=os.getpid(),started_at=time.time()))
        try:
            result=evaluate(method,out,task,student_root=student)
            assert result['simulation_reset_protocol']==EVALUATION_PROTOCOL and result['rollout_count']==150
            if method=='civi-dp':
                result['policy_visual_encoder']=read(out/'protocol.json')['policy_visual_encoder']
                assert result['policy_visual_encoder']==ENCODER
                write(out/'evaluation_complete.json',result)
        except Exception as exc:
            write(marker,dict(state='failed',error=str(exc),finished_at=time.time()))
            raise
        write(marker,dict(state='complete',finished_at=time.time(),results_path=result['results_path']))
        return result

def evaluation_running(task,method):
    from pathlib import Path
    marker=policy_out(task,method)/'evaluation_live.json'
    if not marker.is_file():
        return False
    value=read(marker)
    return value['state']=='running' and Path(f"/proc/{value['pid']}").exists()
