"""Wait for shared features, then train an additional Weight Sort policy."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--method', choices=('imagenet_dp_t', 'dino_dp', 'imagenet_dp_force', 'civi_dp_dino'), required=True)
    parser.add_argument('--dino', type=Path, required=True)
    parser.add_argument('--gpu', required=True)
    args = parser.parse_args()
    out = args.run/'methods'/args.method
    out.mkdir(parents=True, exist_ok=True)
    is_student = args.method == 'civi_dp_dino'
    markers = [args.run/'matrix_data/features_ready.json']
    if is_student:
        # Each patch cache is about 55 GB; do not add a third live cache to
        # the 128 GB host while both raw-image patch baselines still train.
        markers += [args.run/'rendered_ready', args.run/'methods/imagenet_dp_force/complete.json',
                    args.run/'methods/imagenet_dp_t/complete.json', args.run/'methods/dino_dp/complete.json']
    while not all(p.is_file() for p in markers):
        time.sleep(20)
    command = [sys.executable, '-u', str(ROOT/'train.py'), 'student' if is_student else 'baseline',
               '--task', 'forcebench_weight_sort', '--data', str(args.run/'matrix_data'),
               '--gpu', args.gpu, '--dino', str(args.dino), '--batch-size', '32',
               '--validation-batch-size', '32', '--max-steps', '200000', '--validate-every', '2000', '--patience', '20']
    if is_student:
        command += ['--student-out', str(out), '--student-encoder', 'dino',
                    '--student-data', str(args.run/'student_teacher_b128/dp_data')]
    else:
        command += ['--baseline-out', str(out), '--baseline-method',
                    {'imagenet_dp_t':'dp-t', 'dino_dp':'dino-dp', 'imagenet_dp_force':'dp-force'}[args.method]]
    os.chdir(ROOT)
    os.execv(sys.executable, command)


if __name__ == '__main__':
    main()
