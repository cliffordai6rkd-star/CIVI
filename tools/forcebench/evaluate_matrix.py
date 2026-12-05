"""Run one Weight Sort method on the scene/seed grid in the active plan."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
BENCH=ROOT/'third_party/forcebench'


def write(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n');temporary.replace(path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def scene_batches(scene_seeds, num_envs):
    for offset in range(0, len(scene_seeds), num_envs):
        yield offset, scene_seeds[offset:offset + num_envs]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--method',required=True)
    p.add_argument('--gpu',required=True)
    p.add_argument('--dino',type=Path,required=True)
    a=p.parse_args()
    plan=json.loads((a.run/'experiments_8/plan.json').read_text())
    entry=plan['methods'][a.method]
    out=a.run/'experiments_8'/plan.get('results_directory','evaluations')/a.method;out.mkdir(parents=True,exist_ok=True)
    def status(state,**kw):
        value=dict(state=state,method=a.method,physical_gpu=int(a.gpu),updated_at=datetime.now().astimezone().isoformat(),**kw)
        write(out/'status.json',value);print(json.dumps(value),flush=True)
    required=[a.run/entry['complete'],a.run/entry['checkpoint'],BENCH/'.local/latest-validation']
    teacher=a.run/'distill_benchmark_20261202/teacher.pt'
    renderer=a.run/'student_teacher_b128/renderer/best.pt'
    civi=a.method.startswith('civi_')
    pi0=a.method in ('pi0','civi_pi0')
    if civi:required.extend([renderer,a.run/'rendered_ready'])
    status('waiting_for_weights_and_runtime')
    while not all(path.exists() for path in required):time.sleep(20)
    validation_path=Path((BENCH/'.local/latest-validation').read_text().strip())
    if not json.loads(validation_path.read_text()).get('passed'):raise RuntimeError('Simulator validation failed')
    checkpoint=a.run/entry['checkpoint']
    protocol=dict(plan=plan,method=a.method,checkpoint=str(checkpoint),
        checkpoint_sha256=sha(checkpoint) if checkpoint.is_file() else None,
        checkpoint_completion=json.loads((a.run/entry['complete']).read_text()) if pi0 else None,
        renderer_sha256=sha(renderer) if civi else None,teacher_sha256=sha(teacher) if civi else None,
        simulator_revision=subprocess.check_output(['git','-C',str(BENCH),'rev-parse','HEAD'],text=True).strip(),
        simulator_diff_sha256=hashlib.sha256(subprocess.check_output(['git','-C',str(BENCH),'diff','HEAD'])).hexdigest(),
        runtime_validation=str(validation_path),physical_gpu=int(a.gpu),num_envs=plan['evaluation']['num_envs'])
    implementation=['tools/forcebench/teacher_server.py','tools/forcebench/matrix_server.py',
        'tools/forcebench/pi0_matrix_server.py','tools/forcebench/image_preprocessing.py',
        'diffusion_policy/common/observation_stream.py','diffusion_policy/common/wrench_stream.py',
        'diffusion_policy/training/policy_models.py','diffusion_policy/training/data.py',
        'diffusion_policy/model/vision/wrench_preprocessing.py']
    implementation.append('tools/forcebench/action_processing.py')
    protocol['implementation_sha256']={name:sha(ROOT/name) for name in implementation}
    if (out/'protocol.json').exists() and json.loads((out/'protocol.json').read_text())!=protocol:
        raise ValueError('Existing result uses different weights or protocol; do not mix results')
    write(out/'protocol.json',protocol)
    if (out/'results.json').exists():status('complete');return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0,1,2,3',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
    all_rows=[]
    device=f'cuda:{a.gpu}'
    def summarize(rows):
        wins=sum(row['success'] for row in rows)
        return dict(completed_episodes=len(rows),success_count=wins,success_rate=wins/len(rows) if rows else None,
            per_policy_seed={str(seed):dict(success_count=sum(r['success'] for r in rows if r['policy_seed']==seed),
                completed=sum(r['policy_seed']==seed for r in rows)) for seed in plan['policy_seeds']})
    for policy_seed in plan['policy_seeds']:
        directory=out/f'policy_seed_{policy_seed}';directory.mkdir(exist_ok=True)
        processes=[]
        def start(command,port_file,environment=env):
            port_file.unlink(missing_ok=True)
            with port_file.with_suffix('.log').open('a') as log:
                proc=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT)
            processes.append(proc)
            deadline=time.monotonic()+600
            while not port_file.exists():
                if proc.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError(f'Server failed: {port_file.with_suffix(".log")}')
                time.sleep(.3)
            return json.loads(port_file.with_suffix('.metadata.json').read_text())
        port_file=directory/'policy-port'
        def rollout(path,seeds,steps):
            cmd=['bash',str(ROOT/'tools/forcebench/sim.sh'),'scripts/evaluation/inference_forcebench_vectorized.py',
                '--task','weight_sort','--seeds',','.join(map(str,seeds)),'--num_envs',str(len(seeds)),
                '--env_spacing','6','--policy_host','127.0.0.1','--policy_port',port_file.read_text().strip(),
                '--policy_adapter','forcebench_ws','--execute_chunk','1','--max_steps',str(steps),
                '--gripper_hold_mode',plan['evaluation']['gripper_hold_mode'],
                '--final_settle_frames',str(plan['evaluation']['final_settle_frames']),
                '--save_images','--save_rollouts','--output_dir',str(path),'--headless','--enable_cameras','--device',device]
            with path.with_suffix('.log').open('w') as log:
                subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=7200)
        try:
            if pi0:
                rgb_port=directory/'rgb-port'
                cmd=[sys.executable,'-u',str(ROOT/'tools/forcebench/matrix_server.py'),'--method','rgb',
                    '--checkpoint',str(teacher),'--dino',str(a.dino),'--device',device,'--port-file',str(rgb_port)]
                if civi:cmd+=['--teacher',str(teacher),'--renderer',str(renderer)]
                start(cmd,rgb_port)
                # JAX sees only this task's physical GPU; its logical index is zero.
                jax_env=dict(env,CUDA_VISIBLE_DEVICES=a.gpu,XLA_PYTHON_CLIENT_PREALLOCATE='false',PI0_FSDP_DEVICES='1')
                # The PyAV overlay targets Python 3.10; the OpenPI process uses 3.11.
                jax_env['PYTHONPATH']=f'{ROOT}:{BENCH}'
                identity=start(['/home/djhpc/miniconda3/envs/forcevla/bin/python','-u',str(ROOT/'tools/forcebench/pi0_matrix_server.py'),
                    '--training-dir',str(a.run/entry.get('training_directory',a.method)),
                    '--checkpoint-step',str(entry.get('checkpoint_step',20000)),
                    '--rgb-port',rgb_port.read_text().strip(),
                    '--policy-seed',str(policy_seed),'--gripper-ema-alpha',str(plan['evaluation']['gripper_ema_alpha']),
                    '--execution-steps',str(plan['evaluation']['pi0_execution_steps']),
                    '--port-file',str(port_file)],port_file,jax_env)
                if identity['checkpoint']!=str(checkpoint):raise ValueError('pi0 checkpoint mismatch')
            else:
                script='teacher_server.py' if a.method=='teacher' else 'matrix_server.py'
                cmd=[sys.executable,'-u',str(ROOT/'tools/forcebench'/script),'--checkpoint',str(checkpoint),
                    '--dino',str(a.dino),'--device',device,'--policy-seed',str(policy_seed),'--port-file',str(port_file)]
                if a.method!='teacher':cmd+=['--method',a.method]
                cmd+=['--gripper-ema-alpha',str(plan['evaluation']['gripper_ema_alpha'])]
                cmd+=['--execution-steps',str(plan['evaluation']['dp_execution_steps'])]
                if civi:cmd+=['--teacher',str(teacher),'--renderer',str(renderer)]
                identity=start(cmd,port_file)
                if identity['checkpoint_sha256']!=protocol['checkpoint_sha256']:raise ValueError('DP checkpoint mismatch')
            expected_execution=plan['evaluation']['pi0_execution_steps' if pi0 else 'dp_execution_steps']
            if identity['execution_steps']!=expected_execution or identity['transport_execution_steps']!=1:
                raise ValueError('Policy execution horizon mismatch')
            smoke=directory/'smoke'
            if not (smoke/'aggregate.json').exists():rollout(smoke,plan['scene_seeds'][:protocol['num_envs']],10)
            for seed in plan['scene_seeds'][:protocol['num_envs']]:
                summary=json.loads((smoke/f'seed_{seed:03d}/summary.json').read_text())
                if summary['gripper_hold_mode']!=plan['evaluation']['gripper_hold_mode'] or summary['final_settle_frames']!=plan['evaluation']['final_settle_frames']:
                    raise ValueError('Smoke gripper settling protocol mismatch')
            for offset,seeds in scene_batches(plan['scene_seeds'],protocol['num_envs']):
                batch=directory/f'batch_{offset:02d}'
                if not (batch/'aggregate.json').is_file():
                    if batch.exists():batch.rename(batch.with_name(batch.name+f'_incomplete_{time.time_ns()}'))
                    status('evaluating',policy_seed=policy_seed,scene_seeds=seeds,**summarize(all_rows))
                    rollout(batch,seeds,1500)
                import numpy as np
                for seed in seeds:
                    episode=batch/f'seed_{seed:03d}'
                    summary=json.loads((episode/'summary.json').read_text())
                    if summary['seed']!=seed or summary['execute_chunk']!=1 or summary['policy_adapter']!='forcebench_ws':
                        raise ValueError('Rollout protocol mismatch')
                    if summary['gripper_hold_mode']!=plan['evaluation']['gripper_hold_mode'] or summary['final_settle_frames']!=plan['evaluation']['final_settle_frames']:
                        raise ValueError('Rollout gripper settling protocol mismatch')
                    with np.load(episode/'rollout.npz') as trace:
                        actions,states,wrench=trace['actions'],trace['states'],trace['eef_wrenches']
                        if not all(np.isfinite(v).all() for v in (actions,states,wrench)):raise ValueError('Nonfinite sensor/action trace')
                        diagnostic=dict(close_command_frames=int((actions[:,6]<0).sum()),
                            gripper_command_range=[float(actions[:,6].min()),float(actions[:,6].max())],
                            gripper_state_range=[float(states[:,6].min()),float(states[:,6].max())],
                            force_norm_p50_p95=np.quantile(np.linalg.norm(wrench[:,:3],axis=1),[.5,.95]).tolist(),
                            torque_norm_p50_p95=np.quantile(np.linalg.norm(wrench[:,3:],axis=1),[.5,.95]).tolist())
                    all_rows.append(dict(scene_seed=seed,policy_seed=policy_seed,success=bool(summary['success']),
                        success_after_final_settle_only=bool(summary['success'] and summary['termination_reason']!='success'),
                        steps=summary['steps'],clamped_frames=summary['clamped_action_frames'],diagnostic=diagnostic,directory=str(episode)))
                result=dict(protocol=protocol,rollouts=all_rows,**summarize(all_rows))
                write(out/'partial_results.json',result)
            seed_rows=[r for r in all_rows if r['policy_seed']==policy_seed]
            if sum(r['success'] for r in seed_rows)/len(plan['scene_seeds'])<.6:
                write(directory/'needs_diagnostic_review.json',dict(reason='success below 60%',
                    interpretation='Investigate failures; score alone does not establish an implementation bug',
                    protocol_unchanged=True,rollouts=seed_rows))
        except Exception as exc:
            status('failed',error=str(exc),**summarize(all_rows));raise
        finally:
            for proc in reversed(processes):
                proc.terminate()
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
    result=dict(protocol=protocol,rollouts=all_rows,**summarize(all_rows))
    write(out/'results.json',result);status('complete',**summarize(all_rows))


if __name__=='__main__':main()
