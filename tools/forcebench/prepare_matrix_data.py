"""Build one shared Weight Sort cache for the three additional DP baselines."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dino', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    import torch
    import yaml
    from diffusion_policy.training.hdf5_data import prepare, raw_features
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    out = args.run/'matrix_data'
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((ROOT/'tools/forcebench/weight_sort.yaml').read_text())
    config['files'] = str(args.run/'hdf5/episode_*.h5')
    config_path = out/'dataset.yaml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    prepare(config_path, out, 'forcebench_weight_sort', args.dino)
    for kind in ('dino', 'imagenet', 'imagenet-cls'):
        (out/'status.json').write_text(json.dumps(dict(state='encoding', encoder=kind))+'\n')
        raw_features(out, args.dino, kind)
    metadata = torch.load(out/'metadata.pt', weights_only=True, mmap=True)
    record = dict(state='ready', training_episode_ids=metadata['training_episode_ids'],
                  validation_episode_ids=metadata['validation_episode_ids'],
                  frames=len(metadata['frame_indices']),
                  features=['raw_features.pt', 'imagenet_raw_features.pt', 'imagenet_raw_cls.pt'])
    from diffusion_policy.training.pipeline import write_json
    write_json(out/'features_ready.json', record)
    write_json(out/'status.json', record)


if __name__ == '__main__':
    main()
