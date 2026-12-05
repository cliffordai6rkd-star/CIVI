"""Derive XYZ-delta supervision from the existing absolute-action teacher cache."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer
from diffusion_policy.training.policy_models import save
from tools.forcebench.action_processing import POSITION_DELTA


def convert(metadata, states):
    result = copy.deepcopy(metadata)
    anchors = states[metadata['windows'][:, -1], :3]
    result['action'][..., :3] -= anchors[:, None]
    training = result['action'][result['train'], :, :3]
    valid = result['action_valid'][result['train']]
    normalizer = SingleFieldLinearNormalizer.create_fit(training[valid], mode='gaussian')
    for key, value in normalizer.state_dict().items():
        suffix = key.removeprefix('params_dict.')
        result['normalizer_state']['params_dict.action.' + suffix][:3] = value
    result['action_scale'][:3] = normalizer.params_dict['scale'].detach()
    result['action_offset'][:3] = normalizer.params_dict['offset'].detach()
    result['action_representation'] = POSITION_DELTA
    result['teacher_config']['policy']['action_representation'] = POSITION_DELTA
    result['action_transform'] = dict(version=1, xyz='absolute_target_minus_current_measured_tcp',
        state_key='state', reference_observation_index=-1, frame='world', units='metres',
        future_action_reference='same current observation for the entire predicted chunk',
        rotation='absolute_rpy_radians', gripper='absolute_open_minus1_plus1',
        xyz_normalizer_fit='valid training windows only; RPY/gripper/wrench normalizers unchanged')
    restored = result['action'][..., :3] + anchors[:, None]
    error = float((restored - metadata['action'][..., :3]).abs().max())
    assert error < 1e-6
    assert torch.equal(result['action'][..., 3:], metadata['action'][..., 3:])
    return result, error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source=args.source.resolve(); out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    metadata=torch.load(source/'metadata.pt',map_location='cpu',weights_only=True,mmap=True)
    assert metadata['action_representation']=='ee_pose_rpy_absolute'
    ready=json.loads((source/'ready.json').read_text()); parts=[]
    for episode in ready['episodes']:
        with h5py.File(episode['path'],'r') as f:
            group=f[episode['group']]
            state=np.asarray(group['state'],np.float32)
            assert state.shape==(episode['frames'],7) and np.isfinite(state).all()
            parts.append(state)
    converted,error=convert(metadata,torch.from_numpy(np.concatenate(parts)))
    save(out/'metadata.pt',converted)
    for name in ('raw_features.pt','auxiliary.pt','raw_rgb.pt'):
        (out/name).symlink_to(source/name)
    report=dict(source=str(source),representation=POSITION_DELTA,action_transform=converted['action_transform'],
        training_episodes=len(metadata['training_episode_ids']),validation_episodes=len(metadata['validation_episode_ids']),
        conversion_roundtrip_max_abs_m=error,source_metadata_sha256=hashlib.sha256((source/'metadata.pt').read_bytes()).hexdigest(),
        action_scale=converted['action_scale'].tolist(),action_offset=converted['action_offset'].tolist())
    (out/'position_delta.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)


if __name__=='__main__': main()
