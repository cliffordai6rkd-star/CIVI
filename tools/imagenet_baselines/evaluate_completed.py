"""Evaluate a completed teacher/student on the 5090 before the training barrier."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from diffusion_policy.training.pipeline import TASKS
from priority import evaluate_chain, is_trained


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',required=True,choices=tuple(TASKS)+tuple(TASKS.values()))
    parser.add_argument('--method',default='civi-dp',choices=('teacher','civi-dp'))
    args=parser.parse_args()
    task=TASKS.get(args.task,args.task)
    if not is_trained(task,args.method):
        raise RuntimeError(f'{task} / {args.method}: selected weights are not ready')
    # Same policy/environment seeds, reset protocol and output as the main queue.
    result=evaluate_chain(task,args.method)
    print('EVALUATION_COMPLETE',json.dumps(result),flush=True)


if __name__=='__main__':
    main()
