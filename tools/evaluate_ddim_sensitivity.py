"""Paired K4 teacher DDIM comparison on previously seed-discordant states.

Reuses the original teacher server, codecs, and LIBERO evaluator. Only the
teacher's in-memory num_inference_steps is overridden; weights are untouched.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler

import yaml

REPO = Path(__file__).resolve().parents[1]
RUNTIME = REPO / 'data/outputs/2026.11.30/k4_teacher_student_holdout45'
BASE = RUNTIME.parent / 'baselines_patience20'
TASK = 'k4_close_bottom_open_top'
TEACHER = REPO / 'libero_ft_model' / TASK / 'fdp/runs/20261130_holdout45_patience20_v1'
PY = '/home/lcy/miniconda3/envs/fdp/bin/python'
SIM = '/home/lcy/miniconda3/envs/libero_ft/bin/python'
SEEDS = [130000, 130001, 130002]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def environment():
    return {**os.environ, 'CUDA_VISIBLE_DEVICES': '0',
            'PYTHONPATH': ':'.join(map(str, [RUNTIME, BASE, REPO, REPO / 'third_party/libero90',
                                           REPO / 'third_party/libero90/scripts'])),
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'MUJOCO_GL': 'egl',
            'PYOPENGL_PLATFORM': 'egl', 'NO_PROXY': '*', 'SVT_LOG': '1'}


def serve(args):
    sys.path[:0] = environment()['PYTHONPATH'].split(':')
    import serve_policy
    original_load = serve_policy.load_teacher

    def load_for_comparison(*positional, **keyword):
        teacher, cfg = original_load(*positional, **keyword)
        scheduler = teacher.noise_scheduler
        assert type(scheduler).__name__ == 'DDIMScheduler'
        assert teacher.num_inference_steps == 8
        assert not scheduler.config.clip_sample
        assert teacher.scheduler_step_kwargs.get('eta', 0.) == 0.
        assert 1 <= args.steps <= scheduler.config.num_train_timesteps
        scheduler.set_timesteps(8, device=teacher.device)
        original_grid = scheduler.timesteps.tolist()
        teacher.num_inference_steps = args.steps
        scheduler.set_timesteps(args.steps, device=teacher.device)
        write(args.output / 'sampler.json', dict(
            inference_steps=args.steps, baseline_inference_steps=8,
            baseline_timesteps=original_grid, timesteps=scheduler.timesteps.tolist(),
            scheduler_config=dict(scheduler.config), scheduler_step_kwargs=teacher.scheduler_step_kwargs,
            execution_steps=1, checkpoint_sha256=digest(TEACHER / 'best_native.ckpt')))
        return teacher, cfg

    serve_policy.load_teacher = load_for_comparison
    serve_policy.main('teacher', args.port, task=TASK,
                      teacher_checkpoint=TEACHER / 'best_native.ckpt')


def start_server(out, steps, port, expected_hash):
    out.mkdir(parents=True, exist_ok=True)
    command = [PY, '-u', str(Path(__file__).resolve()), '--serve', '--steps', str(steps),
               '--port', str(port), '--output', str(out)]
    with (out / 'policy.log').open('a') as log:
        process = subprocess.Popen(command, cwd=REPO, env=environment(), stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    url = f'http://127.0.0.1:{port}'
    write(out / 'server.json', dict(pid=process.pid, command=command, url=url))
    opener = build_opener(ProxyHandler({}))
    try:
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'Policy exited: {out / "policy.log"}')
            try:
                with opener.open(url + '/status', timeout=2) as response:
                    status = json.load(response)
            except OSError:
                time.sleep(1)
                continue
            assert status['task'] == TASK and status['method'] == 'teacher'
            assert status['checkpoint_sha256'] == expected_hash
            sampler = json.loads((out / 'sampler.json').read_text())
            assert sampler['inference_steps'] == steps and sampler['checkpoint_sha256'] == expected_hash
            return process, url
        raise TimeoutError('Diagnostic policy startup timeout')
    except BaseException:
        stop(process)
        raise


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def launch_evaluation(out, url, ids, seed, repeats, steps):
    config = yaml.safe_load((TEACHER / 'eval_config.yaml').read_text())
    config.update(policy_url=url, output_dir=str(out / 'evaluation'),
                  initial_state_ids=ids, num_initial_states=len(ids), start_seed=seed,
                  seeds_per_state=repeats, diffusion_inference_steps=steps,
                  simulation_reset_protocol='libero_fixture_reset_envseed_per_state_v2')
    config.pop('resume_from', None)
    config_path = out / 'eval_config.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    command = [SIM, '-u', str(BASE / 'eval_remote.py'), '--config', str(config_path)]
    with (out / 'evaluation.log').open('a') as log:
        process = subprocess.Popen(command, cwd=REPO, env=environment(), stdout=log,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    write(out / 'process.json', dict(pid=process.pid, command=command))
    return process


def read_rows(out):
    files = sorted((out / 'evaluation').rglob('rollouts.jsonl'))
    if not files:
        return []
    return [json.loads(line) for line in files[-1].read_text().splitlines() if line.strip()]


def paired_summary(baseline, measured, ids):
    old = {(r['seed'], r['initial_state_id']): r for r in baseline}
    pairs = []
    for row in measured:
        before = old[row['seed'], row['initial_state_id']]
        pairs.append(dict(initial_state_id=row['initial_state_id'], seed=row['seed'],
                          success_8=before['success'], success_20=row['success'],
                          steps_8=before['steps'], steps_20=row['steps']))
    assert len({(r['seed'], r['initial_state_id']) for r in pairs}) == len(pairs)
    per_seed = []
    for seed in SEEDS:
        rows = [r for r in pairs if r['seed'] == seed]
        if not rows:
            continue
        per_seed.append(dict(seed=seed, completed=len(rows),
                             successes_8=sum(r['success_8'] for r in rows),
                             successes_20=sum(r['success_20'] for r in rows),
                             fail_to_success=sum(not r['success_8'] and r['success_20'] for r in rows),
                             success_to_fail=sum(r['success_8'] and not r['success_20'] for r in rows)))
    states = []
    for index in ids:
        rows = sorted((r for r in pairs if r['initial_state_id'] == index), key=lambda r: r['seed'])
        if len(rows) == 3:
            states.append(dict(initial_state_id=index, successes_8=sum(r['success_8'] for r in rows),
                               successes_20=sum(r['success_20'] for r in rows)))
    return dict(completed=len(pairs), planned=len(ids) * 3, per_seed=per_seed,
                successes_8=sum(r['success_8'] for r in pairs),
                successes_20=sum(r['success_20'] for r in pairs),
                fail_to_success=sum(not r['success_8'] and r['success_20'] for r in pairs),
                success_to_fail=sum(r['success_8'] and not r['success_20'] for r in pairs),
                fully_tested_states=states, pairs=pairs)


def publish(out, baseline, measured, ids, state):
    summary = paired_summary(baseline, measured, ids)
    summary.update(state=state, updated_at=time.time(),
                   scope='Diagnostic subset selected for discordant DDIM-8 outcomes; not a 50-state benchmark rate.')
    write(out / 'comparison.json', summary)
    lines = ['# K4 教师：DDIM 8 → 20 步配对复测', '',
             f'状态：{state}；进度：{summary["completed"]}/{summary["planned"]}。', '',
             '只统计原来三个种子结果不一致的 27 个场景，不能代表完整 50 场景成功率。', '',
             '| 种子 | 已测 | 同场景 8 步成功 | 20 步成功 | 失败→成功 | 成功→失败 |',
             '|---|---:|---:|---:|---:|---:|']
    for row in summary['per_seed']:
        lines.append('| ' + ' | '.join(str(row[k]) for k in (
            'seed', 'completed', 'successes_8', 'successes_20', 'fail_to_success', 'success_to_fail')) + ' |')
    (out / 'comparison.md').write_text('\n'.join(lines) + '\n')
    if summary['pairs']:
        with (out / 'paired_rollouts.csv').open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summary['pairs'][0]))
            writer.writeheader()
            writer.writerows(summary['pairs'])
    return summary


def run(args):
    out = args.output.resolve()
    if (out / 'manifest.json').exists():
        raise FileExistsError(f'Use a new output directory: {out}')
    out.mkdir(parents=True, exist_ok=True)
    original = json.loads((TEACHER / 'evaluation_complete.json').read_text())
    assert digest(TEACHER / 'best_native.ckpt') == original['checkpoint_sha256']
    baseline = json.loads(Path(original['results_path']).read_text())['rollouts']
    ids = sorted({r['initial_state_id'] for r in baseline
                  if len({x['success'] for x in baseline if x['initial_state_id'] == r['initial_state_id']}) > 1})
    assert len(baseline) == 150 and len(ids) == 27
    assert sorted({r['seed'] for r in baseline}) == SEEDS
    write(out / 'manifest.json', dict(task=TASK, method='teacher', checkpoint=original['checkpoint'],
          checkpoint_sha256=original['checkpoint_sha256'], source_results=original['results_path'],
          initial_state_ids=ids, policy_seeds=SEEDS, baseline_steps=8, comparison_steps=20,
          environment_seed=130000, execution_steps=1, max_steps=400, settle_steps=5,
          simulation_reset_protocol=original['simulation_reset_protocol'],
          selection='All initial states with at least one success and one failure among the three DDIM-8 seeds',
          started_at=time.time(), pid=os.getpid()))
    write(out / 'baseline_rollouts.json', baseline)
    servers, evaluations = [], []
    try:
        # Reproduce one discordant state for all three seeds before changing the sampler.
        control = out / 'control_ddim8'
        server, url = start_server(control, 8, args.port, original['checkpoint_sha256'])
        servers.append(server)
        process = launch_evaluation(control, url, [ids[0]], SEEDS[0], 3, 8)
        evaluations.append(process)
        if process.wait() != 0:
            raise RuntimeError(f'Control evaluation failed: {control}')
        rows = read_rows(control)
        expected = {(r['seed'], r['initial_state_id']): r for r in baseline}
        discrepancies = [dict(actual=r, expected=expected[r['seed'], r['initial_state_id']]) for r in rows
                         if (r['success'], r['steps']) != (expected[r['seed'], r['initial_state_id']]['success'],
                                                          expected[r['seed'], r['initial_state_id']]['steps'])]
        write(out / 'control_check.json', dict(completed=len(rows), discrepancies=discrepancies, rows=rows))
        if len(rows) != 3 or discrepancies:
            raise RuntimeError('DDIM-8 control did not exactly reproduce baseline; inspect control_check.json')
        stop(server)
        print('DDIM-8 control reproduced all three outcomes and step counts', flush=True)
        workers = []
        for index, seed in enumerate(SEEDS):
            directory = out / f'ddim20_seed{seed}'
            server, url = start_server(directory, 20, args.port + index + 1, original['checkpoint_sha256'])
            servers.append(server)
            process = launch_evaluation(directory, url, ids, seed, 1, 20)
            evaluations.append(process)
            workers.append((directory, process))
        while True:
            rows = [r for directory, _ in workers for r in read_rows(directory)]
            done = all(process.poll() is not None for _, process in workers)
            if any(process.poll() not in (None, 0) for _, process in workers):
                raise RuntimeError('DDIM-20 evaluation failed; inspect worker evaluation.log')
            summary = publish(out, baseline, rows, ids, 'complete' if done else 'running')
            print(json.dumps({k: summary[k] for k in ('state', 'completed', 'successes_8', 'successes_20',
                                                     'fail_to_success', 'success_to_fail')}), flush=True)
            if done:
                assert summary['completed'] == 81
                break
            time.sleep(20)
    except BaseException as exc:
        write(out / 'failure.json', dict(error=repr(exc), time=time.time()))
        raise
    finally:
        for process in evaluations + servers:
            stop(process)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--port', type=int, default=19320)
    parser.add_argument('--serve', action='store_true')
    parser.add_argument('--steps', type=int, default=20)
    args = parser.parse_args()
    serve(args) if args.serve else run(args)
