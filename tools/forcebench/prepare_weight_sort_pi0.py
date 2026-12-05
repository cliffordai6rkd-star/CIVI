"""Create the shared episode split and train-only statistics for pi0."""
import json
import os
from pathlib import Path

import h5py
import numpy as np

RUN = Path(__file__).resolve().parent
SOURCE = RUN.parent/'hdf5'
files = sorted(SOURCE.glob('episode_*.h5'))
if len(files) != 200:
    raise ValueError(f'Expected 200 converted episodes, found {len(files)}')
val = sorted(np.random.default_rng(61).choice(200, 20, replace=False).tolist())
train = sorted(set(range(200))-set(val))
states, actions = [], []
for ep in train:
    with h5py.File(files[ep], 'r') as f:
        if f.attrs['episode_index'] != ep or f.attrs['complete'] != 1:
            raise ValueError(f'Incomplete episode {files[ep]}')
        state, action = f['state'][:], f['actions'][:]
        indices = np.minimum(np.arange(len(action))[:, None]+np.arange(50), len(action)-1)
        states.append(state)
        actions.append(action[indices].reshape(-1, 7))
stats = {}
for key, values in [('state', states), ('actions', actions)]:
    data = np.concatenate(values).astype(np.float64)
    stats[key] = {'mean': np.pad(data.mean(0), (0, 25)).tolist(),
                  'std': np.pad(np.maximum(data.std(0), 1e-6), (0, 25), constant_values=1).tolist()}
(RUN/'data').mkdir(exist_ok=True)
(RUN/'data/norm.json').write_text(json.dumps(stats, indent=2)+'\n')
protocol = dict(task='forcebench_weight_sort', method='civi_pi0_lora' if os.environ.get('CIVI_RENDERED_RGB') else 'pi0_lora',
    prompt='Pick up the box to determine whether it is light or heavy. Put a light box into the black container or a heavy box into the blue container at the side of the table, then release it.',
    source_revision='f71f06cde9d0337fce67321ea1ec5c8f90097314',
    training_episode_ids=train, validation_episode_ids=val, split_seed=61,
    validation=dict(fixed_noise_seed=20261201, sampled_frames=512, interval_steps=1000,
                    description='held-out loss only; no early stopping'),
    early_stopping=False, training_steps=20000, fsdp_devices=int(os.environ.get('PI0_FSDP_DEVICES', '2')), batch_size=4, training_seed=42,
    gradient_accumulation_steps=4 if os.environ.get('PI0_FSDP_DEVICES') == '1' else 1,
    action_representation='absolute_tcp_xyz_rpy_gripper',
    normalization='mean/std on training episodes; actions use padded 50-step chunks', wrench_enters_policy=False,
    rendered_rgb=os.environ.get('CIVI_RENDERED_RGB'))
(RUN/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
print('PREPARED', len(train), len(val), flush=True)
