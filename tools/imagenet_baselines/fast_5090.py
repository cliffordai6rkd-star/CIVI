"""Use the 5090 between local K4 training and the unified rollout phase."""
import os
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from experiment import BASE, CONTROL, MASKED, OLD, REPO, TASKS, read, write
from priority import CHAIN, LOCAL, root

HOST='djhpc@100.97.6.30'
SSH=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',HOST]
F=CONTROL.parent/'fourtask_teacher_student_holdout45'
HOST_CODE=F/'host5090'
HERE=Path(__file__).resolve().parent
K4,K1,K10,S3=TASKS

def transfer(source,destination,names):
    subprocess.run(['rsync','-rtL','--partial-dir=.rsync-partial','--files-from=-',
                    str(source).rstrip('/')+'/',str(destination).rstrip('/')+'/'],
                   input='\n'.join(names)+'\n',text=True,check=True)

def command(task,argv,log):
    env={**os.environ,'CIVI_CHAIN_CONFIG':str(HOST_CODE/'jobs'/task/'job.json'),
         'CIVI_LOCAL_STUDENT':'1','CIVI_POLICY_TRAINER':str(HOST_CODE/'train_policy.py'),
         'CUDA_VISIBLE_DEVICES':'0','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4',
         'PYTHONPATH':os.pathsep.join(map(str,[HOST_CODE,BASE,REPO,HERE,REPO/'third_party/libero90',
                                           REPO/'third_party/libero90/scripts']))}
    with log.open('a') as stream:
        subprocess.run([sys.executable,'-u',*map(str,argv)],env=env,cwd=REPO,stdout=stream,
                       stderr=subprocess.STDOUT,check=True)

def prepare_features(task):
    data=F/'jobs'/task/'data'
    with (data/'prefetch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (data/'raw_features.pt').is_file():
            transfer(f'{HOST}:{CHAIN.parent}/jobs/{task}/data',data,['raw_features.pt'])

def finish_teacher(task):
    dest=root(LOCAL,task,'teacher')
    remote=root(CHAIN,task,'teacher')
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'archived_from_4090.json').is_file() or (dest/'published_to_4090.json').is_file():
        return
    handoff=dest/'handoff_5090.json'
    if not (dest/'complete.json').is_file() and not handoff.exists():
        # The remote trainer handles TERM after an optimizer update and atomically saves latest.pt.
        code="""import os,sys,signal,time,json
from pathlib import Path
out=Path(sys.argv[1]); job=Path(sys.argv[2])
if (out/'complete.json').is_file(): print('complete');sys.exit()
tail=(job/'teacher_training.log').read_text().splitlines()[-1]
if tail.startswith('CHECKPOINTED_STOP ') and (out/'latest.pt').is_file():
    print(tail);sys.exit()
if (job/'child.json').is_file():
    trainer=json.loads((job/'child.json').read_text()); pid=trainer['pid']
else:
    import subprocess
    pid=int(subprocess.check_output(['systemctl','--user','show','-p','MainPID','--value','civi-priority-s3-teacher-v1']))
    trainer={'command':[str(Path.home()/'miniconda3/envs/fdp/bin/python'),'-u',str(job.parents[1]/'train_policy.py'),'--method','teacher','--data',str(job/'data'),'--out',str(out)]}
cmd=Path(f'/proc/{pid}/cmdline')
if cmd.exists() and cmd.read_bytes():
    argv=cmd.read_bytes().decode().strip('\\0').split('\\0')
    assert argv==trainer['command'] and argv[argv.index('--out')+1]==str(out)
    assert argv[argv.index('--method')+1]=='teacher'
    os.kill(pid,signal.SIGTERM)
    for _ in range(300):
        if not cmd.exists() or not cmd.read_bytes():break
        time.sleep(1)
if (out/'complete.json').is_file():print('complete');sys.exit()
tail=(job/'teacher_training.log').read_text().splitlines()[-1]
assert tail.startswith('CHECKPOINTED_STOP ') and (out/'latest.pt').is_file(),tail
print(tail)
"""
        result=subprocess.check_output([*SSH,'python3','-',str(remote),str(CHAIN.parent/'jobs'/task)],
                                       input=code,text=True,timeout=360).strip()
        if result=='complete':
            while not (dest/'archived_from_4090.json').is_file():time.sleep(15)
            return
        files=['latest.pt','best.pt','best_native.ckpt','protocol.json','status.json','validation.jsonl','training.jsonl']
        transfer(f'{HOST}:{remote}',dest,files)
        write(handoff,dict(source=str(remote),saved_step=int(result.split()[-1])))
    if not (dest/'complete.json').is_file():
        command(task,[HOST_CODE/'train_policy.py','--method','teacher','--data',HOST_CODE/'jobs'/task/'data',
                      '--out',dest],dest/'continuation_5090.log')
    assert (dest/'complete.json').is_file()
    if handoff.exists() and not (dest/'published_to_4090.json').exists():
        transfer(dest,f'{HOST}:{remote}',['best_native.ckpt','best.pt','protocol.json','training.jsonl','validation.jsonl','status.json'])
        transfer(dest,f'{HOST}:{remote}',['complete.json'])
        write(dest/'published_to_4090.json',dict(destination=str(remote)))

def distill(task):
    run=root(LOCAL,task,'civi-dp')
    remote=root(CHAIN,task,'civi-dp')
    run.mkdir(parents=True,exist_ok=True)
    if (run/'renderer_sent_to_4090.json').exists():
        return
    command(task,[HERE/'train_masked_student.py','--renderer-only'],run/'distillation_5090.log')
    assert (run/'renderer/selection.json').is_file() and (run/'renderer/best.pt').is_file()
    transfer(run,f'{HOST}:{remote}', ['renderer/best.pt','renderer/selection.json','renderer/training.json',
                                     'response_head.pt','protocol.json'])
    write(run/'renderer_from_5090.json', dict(task=task,selected_epoch=read(run/'renderer/selection.json')['selected_epoch']))
    transfer(run,f'{HOST}:{remote}', ['renderer_from_5090.json'])
    write(run/'renderer_sent_to_4090.json',dict(destination=str(remote)))

def finish_s3_if_available():
    remote=root(CHAIN,S3,'civi-dp')
    run=root(LOCAL,S3,'civi-dp')
    run.mkdir(parents=True,exist_ok=True)
    code="""import os,sys
from pathlib import Path
owner=Path(sys.argv[1])/'student_owner'
try: owner.symlink_to('5090')
except FileExistsError: pass
print(os.readlink(owner))"""
    owner=subprocess.check_output([*SSH,'python3','-',str(remote)],input=code,text=True).strip()
    if owner=='4090':
        return
    assert owner=='5090'
    write(run/'local_owner.json',dict(host=owner))
    prepare_features(S3)
    finish_teacher(S3)
    command(S3,[HERE/'train_masked_student.py'],run/'training_5090.log')


def main():
    while not (root(LOCAL,K4,'civi-dp')/'dp/complete.json').exists():
        time.sleep(20)
    # A finished teacher can start distillation immediately, ahead of a teacher migration.
    if (root(LOCAL,K10,'teacher')/'archived_from_4090.json').is_file():
        prepare_features(K10)
        distill(K10)
    prepare_features(K1)
    finish_teacher(K1)
    distill(K1)
    prepare_features(K10)
    while not (root(LOCAL,K10,'teacher')/'archived_from_4090.json').is_file():
        time.sleep(20)
    distill(K10)
    finish_s3_if_available()

if __name__=='__main__':
    if '--prefetch' in sys.argv:
        for task in (K1,K10,S3):
            prepare_features(task)
    else:
        main()
