"""Shared four-task ImageNet baseline experiment settings."""
from pathlib import Path
import json

VERSION = '20261130_imagenet_vitb16_holdout45_v1'
MASKED = '20261130_holdout45_independent_mask_v1'
OLD = '20261130_holdout45_patience20_v1'
ENCODER = 'torchvision/vit_b_16/IMAGENET1K_V1'
WEIGHTS_SHA256 = 'c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9'
TASKS = ('k4_close_bottom_open_top', 'k1_open_top_put_bowl', 'k10_close_put_blackbowl', 's3_pick_book_place_leftcaddy')
METHODS = ('dp-t', 'dp-force')
REMOTE = Path('/home/djhpc/civi_imagenet_baselines_20261130')
ORIGINAL = Path('/home/djhpc/civi_baselines_20261130')
REPO = Path('/home/lcy/code/civi')
CONTROL = REPO/'data/outputs/2026.11.30/imagenet_baselines_holdout45'
BASE = CONTROL.parent/'baselines_patience20'
EVALUATION_PROTOCOL = 'libero_fixture_reset_envseed_per_state_v2'


def current_evaluation(out):
    path = out/'evaluation_complete.json'
    if not path.is_file():
        return None
    record = read(path)
    if record.get('simulation_reset_protocol') != EVALUATION_PROTOCOL:
        return None
    assert record['rollout_count'] == 150
    return record


def run_path(parent, task, method):
    return parent/task/method/'runs'/VERSION


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    temp.replace(path)
