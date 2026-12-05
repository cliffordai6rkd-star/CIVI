"""Collect completed ImageNet baseline checkpoints, evaluate on the 5090, and publish paired success-rate tables."""
from concurrent.futures import ThreadPoolExecutor
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

from experiment import BASE, CONTROL, ENCODER, METHODS, REMOTE, REPO, TASKS, VERSION, read, run_path, write, EVALUATION_PROTOCOL, current_evaluation
from matrix import write_matrix
from priority import ALL, collect_chains, evaluate_chain, evaluation_running, is_trained, policy_out

sys.path[:0]=[str(BASE),str(BASE.parent/'k4_teacher_student_holdout45')]
from evaluation_dispatcher import start, finish
from run_pipeline import ENV, PY, stop_policy, wait_policy, resume_baseline

HOST='djhpc@100.97.6.30'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8']
LOCAL=REPO/'libero_ft_model'
KEYS=[(task,method) for task in TASKS for method in METHODS]


def fetch(archived):
    cmd=[*SSH,HOST,'python3',str(REMOTE/'snapshot.py'),*[task+'__'+method for task,method in archived]]
    rows=json.loads(subprocess.check_output(cmd,timeout=60,text=True))
    for row in rows:
        task,method=row['task'],row['method']
        if row['state']!='trained' or (task,method) in archived:
            continue
        out=run_path(LOCAL,task,method)
        out.mkdir(exist_ok=True,parents=True)
        remote=run_path(REMOTE/'outputs',task,method)
        names=['best.pt','protocol.json','complete.json','data_ready.json','training.jsonl','validation.jsonl']
        subprocess.run(['rsync','-rt','--partial-dir=.rsync-partial','--files-from=-','-e',' '.join(SSH),
                        f'{HOST}:{remote}/',str(out)+'/'],input='\n'.join(names)+'\n',text=True,check=True,timeout=600)
        digest=hashlib.sha256((out/'best.pt').read_bytes()).hexdigest()
        if digest!=row['sha256'] or read(out/'protocol.json')['policy_visual_encoder']!=ENCODER:
            raise ValueError(f'Incorrect archived checkpoint for {task} / {method}')
        write(out/'archived_from_4090.json',dict(sha256=digest,remote=str(remote),encoder=ENCODER))
        archived.add((task,method))
    return rows


def refresh_rows(archived, previous):
    """Keep local evaluation usable when the remote training host is offline."""
    rows=previous
    try:
        rows=fetch(archived)
        collect_chains()
        return rows,None
    except (OSError,subprocess.SubprocessError) as exc:
        print('SYNC_RETRY',repr(exc),flush=True)
        return rows,repr(exc)


def ready_evaluations(pending,complete,active,retry,*,evaluate_ready=False,now=None):
    if pending and not evaluate_ready:
        return []
    now=time.time() if now is None else now
    # Complete K4's comparison first, then process the other tasks in order.
    order=sorted(ALL,key=lambda key:TASKS.index(key[0])) if evaluate_ready else ALL
    return [key for key in order if key not in pending and key not in complete
            and key not in active and retry.get(key,0)<=now]


def evaluate(task,method):
    out=run_path(LOCAL,task,method)
    port=19530+KEYS.index((task,method))
    url=f'http://127.0.0.1:{port}'
    with (out/'policy.log').open('a') as log:
        server=subprocess.Popen([PY,'-u',str(BASE/'policy_service.py'),'--out',str(out),
                                 '--bind','127.0.0.1','--port',str(port)],cwd=REPO,env=ENV,stdout=log,stderr=subprocess.STDOUT)
    try:
        info=wait_policy(url,method,server,task)
        assert info['policy_visual_encoder']==ENCODER
        assert info['checkpoint_sha256']==read(out/'archived_from_4090.json')['sha256']
        job=start(url,info,out,resume_from=resume_baseline(out,info,url))
        if job['process'].wait():
            raise RuntimeError('Simulation failed; see '+str(out/'evaluation.log'))
        finish(url,job)
        complete=read(out/'evaluation_complete.json')
        result=read(Path(complete['results_path']))
        pairs={(r['initial_state_id'],r['seed']) for r in result['rollouts']}
        assert pairs=={(idx,seed) for idx in range(50) for seed in (130000,130001,130002)}
        assert complete['simulation_reset_protocol']==EVALUATION_PROTOCOL
        assert all(r['env_seed']==130000+r['initial_state_id'] for r in result['rollouts'])
        complete['policy_visual_encoder']=ENCODER
        write(out/'evaluation_complete.json',complete)
    finally:
        stop_policy(server)


def publish(rows,errors,pending,active,complete,*,remote_sync=None,evaluate_ready=False):
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    results=[]
    for remote in rows:
        row=remote.copy()
        task,method=row['task'],row['method']
        key=task+'__'+method
        out=run_path(LOCAL,task,method)
        trials=wins=0
        state={'trained':'等待测评','training':'训练中','failed':'训练进程异常','encoding_rgb':'提取视觉特征'}[row['state']]
        done=current_evaluation(out)
        if done is not None:
            trials,wins=done['rollout_count'],done['success_count']
            state='已完成'
            row.update(per_seed=done['per_seed'],results_path=done['results_path'])
        elif (task,method) in active and (out/'evaluation').exists():
            logs=sorted((out/'evaluation').rglob('rollouts.jsonl'),key=lambda p:p.stat().st_mtime)
            if logs:
                lines=logs[-1].read_text().splitlines()
                outcomes=[json.loads(s) for s in lines if s.endswith('}')]
                trials,wins=len(outcomes),sum(o['success'] for o in outcomes)
                state='闭环测评中'
        if key in errors:
            state='测评重试'
            row['error']=errors[key]
        row.update(rollouts=trials,success_count=wins,stage=state,
                   success_rate=wins/trials if trials else None)
        results.append(row)
    display_active=set(active) | {key for key in ALL if evaluation_running(*key)}
    phase=('训练与已完成模型测评' if display_active else '训练') if pending else ('全部完成' if len(complete)==len(ALL) else '统一测评')
    if evaluate_ready and pending:
        phase='本机测评' if display_active else '等待剩余模型归档'
    write(CONTROL/'results.json',dict(updated_at=now,version=VERSION,encoder=ENCODER,jobs=results,
          phase=phase,training_pending=pending,archived_policy_count=len(ALL)-len(pending),
          evaluations_complete=[k for k in ALL if k in complete],evaluations_active=list(display_active),
          remote_sync=remote_sync,evaluate_ready=evaluate_ready))
    try:
        write_matrix(results,now,phase,pending,display_active,errors,
                     remote_sync=remote_sync,evaluate_ready=evaluate_ready)
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        # Other training queues may be writing their independent progress files.
        print('MATRIX_REFRESH_DEFERRED',str(exc),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluate-ready',action='store_true',
                        help='Evaluate locally archived models before all training has finished')
    parser.add_argument('--methods',nargs='+',choices=('teacher',*METHODS,'civi-dp'),
                        default=('teacher',*METHODS,'civi-dp'),help='Methods to evaluate in this run')
    args=parser.parse_args()
    selected={key for key in ALL if key[1] in args.methods}
    CONTROL.mkdir(exist_ok=True,parents=True)
    own=(CONTROL/'monitor.lock').open('a')
    fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu=(BASE/'gpu0.lock').open('a')
    owns_gpu=False
    archived={k for k in KEYS if (run_path(LOCAL,*k)/'archived_from_4090.json').exists()}
    active={};errors={};retry={}
    previous=read(CONTROL/'results.json') if (CONTROL/'results.json').is_file() else {}
    rows=previous.get('jobs',[])
    last_sync=(previous.get('remote_sync') or {}).get('last_success_at',previous.get('updated_at'))
    with ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            for key,job in list(active.items()):
                if job.done():
                    del active[key]
                    try:
                        job.result(); errors.pop('__'.join(key),None)
                    except Exception as exc:
                        traceback.print_exc()
                        errors['__'.join(key)]=str(exc); retry[key]=time.time()+60
            if owns_gpu and not active:
                fcntl.flock(gpu,fcntl.LOCK_UN); owns_gpu=False
            rows,sync_error=refresh_rows(archived,rows)
            if sync_error is None:
                last_sync=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
            remote_sync=dict(state='unreachable' if sync_error else 'connected',last_success_at=last_sync,
                             error=sync_error)
            if not rows:
                time.sleep(30);continue
            pending=[key for key in ALL if not is_trained(*key)]
            complete={key for key in ALL if current_evaluation(policy_out(*key)) is not None}
            publish(rows,errors,pending,active,complete,remote_sync=remote_sync,evaluate_ready=args.evaluate_ready)
            if selected <= complete:
                return
            ready=[key for key in ready_evaluations(pending,complete,active,retry,evaluate_ready=args.evaluate_ready)
                   if key in selected]
            if ready and not owns_gpu:
                try:
                    fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);owns_gpu=True
                except BlockingIOError:
                    pass
            if owns_gpu:
                for key in ready[:4-len(active)]:
                    errors.pop('__'.join(key),None)
                    worker=evaluate if key[1] in METHODS else evaluate_chain
                    active[key]=pool.submit(worker,*key)
                publish(rows,errors,pending,active,complete,remote_sync=remote_sync,evaluate_ready=args.evaluate_ready)
            time.sleep(30)


if __name__=='__main__':
    main()
