"""Wait for GPU runtime validation, then evaluate the Weight Sort teacher."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / 'third_party/forcebench'


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--num-envs', type=int, default=2)
    parser.add_argument('--seed-start', type=int, default=300)
    parser.add_argument('--policy-seed', type=int, default=42)
    parser.add_argument('--execution-steps', type=int, default=1)
    parser.add_argument('--gripper-hold-mode', choices=('last_policy_command', 'measured_state'),
                        default='last_policy_command', help='measured_state uses the original ForceBench settling behavior')
    parser.add_argument('--scene-seeds', help='Explicit ordered scene list; overrides --seed-start/--episodes')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dino', type=Path, help='Local copy of the frozen DINO backbone on this host')
    parser.add_argument('--image-preprocessing', choices=('lerobot_av1', 'raw'), default='lerobot_av1')
    args = parser.parse_args()
    if args.episodes < 1 or not 1 <= args.num_envs <= 2 or args.seed_start < 0 or not 1 <= args.execution_steps <= 8:
        parser.error('Use positive episode counts, 1-2 environments, nonnegative seeds and execution steps in [1,8]')
    scenes = [int(s) for s in args.scene_seeds.split(',')] if args.scene_seeds else list(range(args.seed_start,args.seed_start+args.episodes))
    if not scenes or min(scenes)<0 or len(set(scenes))!=len(scenes):
        parser.error('Scene seeds must be distinct nonnegative integers')
    args.episodes = len(scenes)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)

    def status(state, **values):
        record = dict(state=state, updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                      planned_episodes=args.episodes, **values)
        write(out / 'status.json', record)
        print(json.dumps(record), flush=True)

    status('waiting_for_validated_simulator')
    marker = BENCH / '.local/latest-validation'
    while True:
        if marker.is_file():
            validation_path = Path(marker.read_text().strip())
            validation = json.loads(validation_path.read_text())
            if not validation.get('passed'):
                raise RuntimeError('Simulator validation did not pass')
            break
        active = subprocess.run(['systemctl', '--user', 'is-active', '--quiet', 'civi-forcebench-sim-setup'])
        if active.returncode:
            status('blocked_by_simulator_setup')
            raise RuntimeError('Simulator setup stopped before passing GPU/transport validation')
        time.sleep(20)

    from teacher_server import sha256
    from tools.forcebench.image_preprocessing import image_preprocessing_config
    import torch
    torch.set_num_threads(2)
    checkpoint = args.checkpoint.resolve()
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    protocol = dict(task='weight_sort', method='contact_aware_dp_teacher',
                    checkpoint=str(checkpoint), checkpoint_sha256=sha256(checkpoint),
                    checkpoint_step=saved['optimizer_step'],
                    observation_preprocessing=saved['metadata']['observation_preprocessing'],
                    online_image_preprocessing=image_preprocessing_config(args.image_preprocessing),
                    source_revision=subprocess.check_output(['git', '-C', str(BENCH), 'rev-parse', 'HEAD'], text=True).strip(),
                    runtime_validation=str(validation_path),
                    physics_hz=60, control_hz=15, max_control_steps=1500, final_settle_frames=8,
                    evaluation_env_seeds=scenes,
                    policy_seed=args.policy_seed, num_envs=args.num_envs,
                    ddim_steps=saved['metadata']['diffusion_inference_steps'], execute_chunk=1,
                    policy_execution_steps=args.execution_steps, observation_update_hz=15,
                    final_settle_gripper=('hold_last_policy_command' if args.gripper_hold_mode == 'last_policy_command'
                                          else 'upstream_measured_state'), gripper_ema_alpha=1.0,
                    implementation_sha256={name:sha256(ROOT/name) for name in (
                        'tools/forcebench/teacher_server.py','tools/forcebench/action_processing.py',
                        'tools/forcebench/image_preprocessing.py',
                        'third_party/forcebench/scripts/evaluation/inference_forcebench_vectorized.py',
                        'third_party/forcebench/forcebench/control.py',
                        'third_party/forcebench/forcebench/tasks/weight_sort/spec.py')},
                    action_representation='absolute_tcp_xyz_rpy_gripper',
                    action_postprocessing='official XYZ workspace and gripper limits; periodic RPY canonicalization',
                    evaluation_scope='Dataset scene reconstruction; includes training scenes' if min(scenes)<200 else 'Held-out scene seeds',
                    training_episode_ids=saved['protocol']['training_episode_ids'],
                    validation_episode_ids=saved['protocol']['validation_episode_ids'])
    del saved
    old = out / 'protocol.json'
    if old.exists() and json.loads(old.read_text()) != protocol:
        raise ValueError('Existing evaluation has different weights or protocol; use a new output directory')
    write(old, protocol)
    if (out / 'results.json').exists():
        status('complete', **{k:v for k,v in json.loads((out / 'results.json').read_text()).items() if k != 'protocol'})
        return
    port_file = out / 'policy-port'
    port_file.unlink(missing_ok=True)
    command = [sys.executable, '-u', str(ROOT / 'tools/forcebench/teacher_server.py'),
               '--checkpoint', str(checkpoint), '--policy-seed', str(args.policy_seed),
               '--device', args.device,
               '--image-preprocessing', args.image_preprocessing,
               '--execution-steps', str(args.execution_steps),
               '--port-file', str(port_file)]
    if args.dino is not None:
        command += ['--dino', str(args.dino.resolve())]
    server = None
    env = dict(os.environ, PYTHONNOUSERSITE='1',
               PYTHONPATH=os.pathsep.join((str(ROOT), str(BENCH), os.environ.get('PYTHONPATH', ''))),
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    completed = []

    def rollout(directory, seeds, steps):
        command = ['bash', str(ROOT / 'tools/forcebench/sim.sh'),
                   'scripts/evaluation/inference_forcebench_vectorized.py',
                   '--task', 'weight_sort', '--seeds', ','.join(map(str,seeds)), '--num_envs', str(len(seeds)),
                   '--env_spacing', '6', '--policy_host', '127.0.0.1',
                   '--policy_port', port_file.read_text().strip(), '--policy_adapter', 'forcebench_ws',
                   '--execute_chunk', '1', '--max_steps', str(steps), '--save_images', '--save_rollouts',
                   '--gripper_hold_mode', args.gripper_hold_mode, '--final_settle_frames', '8',
                   '--output_dir', str(directory), '--headless', '--enable_cameras', '--device', args.device]
        with directory.with_suffix('.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=7200)

    try:
        status('starting_teacher')
        with (out / 'policy.log').open('a') as log:
            server = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 240
        while not port_file.exists():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('Teacher startup failed; see policy.log')
            time.sleep(.2)
        identity = json.loads(port_file.with_suffix('.metadata.json').read_text())
        if identity['checkpoint_sha256'] != protocol['checkpoint_sha256']:
            raise ValueError('Teacher server loaded a different checkpoint')
        if identity['online_image_preprocessing'] != protocol['online_image_preprocessing']:
            raise ValueError('Teacher server uses different image preprocessing')
        if identity['execution_steps'] != args.execution_steps or identity['transport_execution_steps'] != 1:
            raise ValueError('Teacher action execution horizon mismatch')
        smoke = out / 'teacher-smoke'
        if not (smoke / 'aggregate.json').is_file():
            status('teacher_closed_loop_smoke')
            rollout(smoke, scenes[:args.num_envs], 10)
        for seed in scenes[:args.num_envs]:
            summary = json.loads((smoke / f'seed_{seed:03d}/summary.json').read_text())
            if not 0 < summary['steps'] <= 10 or summary['policy_adapter'] != 'forcebench_ws':
                raise ValueError('Teacher closed-loop smoke did not complete correctly')
            if summary['gripper_hold_mode'] != args.gripper_hold_mode or summary['final_settle_frames'] != 8:
                raise ValueError('Teacher closed-loop smoke uses a different gripper settling protocol')
        for offset in range(0,len(scenes),args.num_envs):
            seeds=scenes[offset:offset+args.num_envs]
            directory = out / f'seeds_{seeds[0]}_{seeds[-1]}'
            if not (directory / 'aggregate.json').is_file():
                if directory.exists():
                    # Failed partial batches remain available for diagnosis.
                    directory.rename(directory.with_name(directory.name + f'_incomplete_{time.time_ns()}'))
                status('evaluating', completed_episodes=len(completed), current_env_seeds=seeds)
                rollout(directory, seeds, 1500)
            for seed in seeds:
                summary = json.loads((directory / f'seed_{seed:03d}/summary.json').read_text())
                if summary['seed'] != seed or summary['execute_chunk'] != 1 or summary['policy_adapter'] != 'forcebench_ws':
                    raise ValueError('Rollout identity or execution protocol mismatch')
                if summary['gripper_hold_mode'] != args.gripper_hold_mode or summary['final_settle_frames'] != 8:
                    raise ValueError('Rollout gripper settling protocol mismatch')
                completed.append(dict(seed=seed, success=bool(summary['success']), steps=summary['steps'],
                                      first_success_step=summary['first_success_step'],
                                      success_after_final_settle_only=bool(summary['success'] and summary['termination_reason'] != 'success'),
                                      clamped_frames=summary['clamped_action_frames'], directory=str(directory)))
            successes = sum(row['success'] for row in completed)
            write(out / 'partial_results.json', dict(protocol=protocol, rollouts=completed,
                  completed_episodes=len(completed), success_count=successes, success_rate=successes / len(completed)))
            status('evaluating', completed_episodes=len(completed), success_count=successes,
                   success_rate=successes / len(completed))
        result = dict(protocol=protocol, completed_episodes=len(completed),
                      success_count=sum(row['success'] for row in completed),
                      success_rate=sum(row['success'] for row in completed) / len(completed), rollouts=completed)
        write(out / 'results.json', result)
        status('complete', **{k:v for k,v in result.items() if k not in ('protocol', 'rollouts')})
    except Exception as error:
        status('failed', error=str(error), completed_episodes=len(completed))
        raise
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == '__main__':
    main()
