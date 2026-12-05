"""Collect the eight held-out Weight Sort evaluations on the remote 4090s."""
import argparse
import csv
from datetime import datetime
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
REMOTE_RUN = '/home/djhpc/civi_forcebench_weight_sort_20261202'
RESULTS = 'evaluations_scenes300_499_seed42_chunk8_pi050_original_release'
SCENE_SEEDS = set(range(300, 500))


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def result_record(directory):
    final = read(directory / 'results.json')
    result = final or read(directory / 'partial_results.json')
    status = read(directory / 'status.json')
    if result is None:
        return dict(complete=False, completed=0, successes=0, outcomes=[], status=status)
    outcomes = [(row.get('scene_seed', row.get('seed')), row.get('policy_seed', 42),
                 bool(row['success'])) for row in result['rollouts']]
    if len(outcomes) != result['completed_episodes'] or len({(s, p) for s, p, _ in outcomes}) != len(outcomes):
        raise ValueError(f'Invalid rollout counts in {directory}')
    if any(p != 42 or s not in SCENE_SEEDS for s, p, _ in outcomes):
        raise ValueError(f'Unexpected scene or policy seed in {directory}')
    if sum(ok for _, _, ok in outcomes) != result['success_count']:
        raise ValueError(f'Inconsistent success count in {directory}')
    if final and {s for s, _, _ in outcomes} != SCENE_SEEDS:
        raise ValueError(f'Incomplete final scene coverage in {directory}')
    protocol = result['protocol']
    evaluation = protocol.get('plan', {}).get('evaluation', protocol)
    if evaluation.get('final_settle_gripper') != 'upstream_measured_state':
        raise ValueError(f'Unexpected release protocol in {directory}')
    return dict(complete=bool(final), completed=len(outcomes), successes=result['success_count'],
                after_settle_only=sum(row.get('success_after_final_settle_only', False) for row in result['rollouts']),
                outcomes=outcomes, status=status)


def remote_snapshot(run):
    plan = read(run / 'experiments_8/plan.json')
    supported_results = {5: RESULTS, 6: 'evaluations_baselines_20261205_s300_499_seed42_pi027500'}
    if (plan['results_directory'] != supported_results.get(plan['version'])
            or plan['scene_seeds'] != sorted(SCENE_SEEDS) or plan['policy_seeds'] != [42]):
        raise ValueError('Active remote plan is not the requested retest')
    methods = {}
    for name, entry in plan['methods'].items():
        row = result_record(run / 'experiments_8' / plan['results_directory'] / name)
        row.update(label=entry['label'], gpu=entry['gpu'], training_complete=(run / entry['complete']).exists())
        if name == 'civi_pi0':
            row['training_status'] = read(run / 'civi_pi0/status.json')
        methods[name] = row
    units = {}
    for gpu in range(4):
        unit = f'civi-forcebench-matrix-gpu{gpu}.service'
        check = subprocess.run(['systemctl', '--user', 'is-active', unit], text=True, capture_output=True)
        stage = run / f'experiments_8/queues/gpu{gpu}.stage'
        units[str(gpu)] = dict(state=check.stdout.strip(), stage=stage.read_text().strip() if stage.exists() else None)
    return dict(methods=methods, units=units, plan_version=plan['version'],
                results_directory=plan['results_directory'])


def evaluation_state(methods, units):
    if all(row['complete'] for row in methods.values()):
        return 'complete'
    if any(unit['state'] in ('active', 'activating') for unit in units.values()):
        return 'evaluating'
    return 'stopped_with_failures' if any(unit['state'] == 'failed' for unit in units.values()) else 'paused'


def comparisons(methods):
    pairs = [('teacher_vs_dino', 'teacher', 'dino_dp'),
             ('civi_dino_vs_dino', 'civi_dp_dino', 'dino_dp'),
             ('civi_imagenet_vs_imagenet', 'civi_dp_imagenet', 'imagenet_dp_t'),
             ('civi_pi0_vs_pi0', 'civi_pi0', 'pi0')]
    result = {}
    for label, method, baseline in pairs:
        if method not in methods or baseline not in methods:
            continue
        a, b = methods[method], methods[baseline]
        if not (a['complete'] and b['complete']):
            result[label] = dict(state='waiting_for_both_complete_200')
            continue
        aa, bb = ({(s, p): ok for s, p, ok in row['outcomes']} for row in (a, b))
        result[label] = dict(state='complete', improvement_percentage_points=(a['successes']-b['successes']) / 2,
                             method_only_success=sum(aa[k] and not bb[k] for k in aa),
                             baseline_only_success=sum(bb[k] and not aa[k] for k in aa))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', action='store_true')
    parser.add_argument('--run', type=Path, default=Path(REMOTE_RUN))
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/forcebench/full_retest_monitor')
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.snapshot:
        print(json.dumps(remote_snapshot(args.run)))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    command = ['ssh', '-o', 'ControlPath=none', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=12',
               'djhpc@100.97.6.30', '/home/djhpc/miniconda3/envs/fdp/bin/python',
               f'{REMOTE_RUN}/experiments_8/code/tools/forcebench/monitor_retest.py', '--snapshot']
    while True:
        now = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
        try:
            data = json.loads(subprocess.check_output(command, text=True, timeout=45))
            methods = data['methods']
            complete = all(row['complete'] for row in methods.values())
            failed = [gpu for gpu, unit in data['units'].items() if unit['state'] == 'failed']
            record = dict(updated_at=now, state=evaluation_state(methods, data['units']),
                          plan_version=data['plan_version'], results_directory=data['results_directory'],
                          scene_seed_range=[300, 499], policy_seeds=[42],
                          planned_rollouts=200*len(methods), completed_rollouts=sum(r['completed'] for r in methods.values()),
                          methods=methods, remote_units=data['units'], failed_remote_queues=failed,
                          comparisons=comparisons(methods),
                          com_sort_training='Not launched; effectiveness criterion awaits user confirmation')
            write(args.output / 'progress.json', record)
            stream = io.StringIO()
            writer = csv.writer(stream)
            writer.writerow(['method', 'training', 'evaluation_gpu', 'completed', 'planned', 'successes', 'success_rate', 'final'])
            for name, row in methods.items():
                training = 'complete' if row['training_complete'] else row.get('training_status', {}).get('optimizer_steps', 'pending')
                writer.writerow([row['label'], training, row['gpu'], row['completed'], 200, row['successes'],
                                 f"{row['successes']/row['completed']:.2%}" if row['completed'] else '', row['complete']])
            temp = args.output / 'success_rates.csv.tmp'
            temp.write_text(stream.getvalue(), encoding='utf-8-sig')
            temp.replace(args.output / 'success_rates.csv')
            write(args.output / 'status.json', dict(updated_at=now, state=record['state'],
                  completed_rollouts=record['completed_rollouts'], failed_remote_queues=failed))
            if complete:
                write(args.output / 'results.json', record)
            print(json.dumps(dict(updated_at=now, state=record['state'], completed=record['completed_rollouts'], failed_queues=failed)), flush=True)
            if complete or args.once:
                return
        except Exception as error:
            write(args.output / 'status.json', dict(updated_at=now, state='collection_error', error=str(error)))
            print(f'COLLECTION_ERROR {error}', file=sys.stderr, flush=True)
            if args.once:
                raise
        time.sleep(60)


if __name__ == '__main__':
    main()
