"""Configurable two-camera HDF5 trajectories, without a LeRobot conversion.

    Supports one episode per file or episode groups inside files. Action/wrench
    rows must already share the observation clock; asynchronous sensors must be
    aligned before this loader (never silently truncate or use future samples).
"""
import copy
import fnmatch
import glob
import io
import re
from pathlib import Path
import h5py
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import yaml
from diffusion_policy.common.wrench_stream import WrenchObservationStream
from diffusion_policy.model.common.normalizer import LinearNormalizer


def read_hdf5_config(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    for key in ('files',):
        values = config[key]
        if isinstance(values, str):
            values = [values]
        config[key] = [str((path.parent / v).resolve()) if not Path(v).is_absolute() else v for v in values]
    return config


def image_tensor(value, *, color_order='rgb', flip_vertical=False):
    value = np.asarray(value)
    if value.ndim <= 1 or value.dtype.kind in ('S', 'O'):
        encoded = value.item() if value.ndim == 0 else value.tobytes()
        with Image.open(io.BytesIO(encoded)) as image:
            rgb = np.asarray(image.convert('RGB'))
    else:
        if value.ndim != 3 or value.dtype != np.uint8:
            raise ValueError('Images must be uint8 HWC/CHW or encoded JPEG/PNG bytes')
        rgb = value.transpose(1, 2, 0) if value.shape[0] == 3 and value.shape[-1] != 3 else value
        if rgb.shape[-1] != 3:
            raise ValueError('Expected three RGB channels')
    if color_order == 'bgr':
        rgb = rgb[..., ::-1]
    elif color_order != 'rgb':
        raise ValueError('color_order must be rgb or bgr')
    if flip_vertical:
        rgb = rgb[::-1]
    rgb = np.asarray(Image.fromarray(np.ascontiguousarray(rgb)).resize((224, 224), Image.Resampling.BILINEAR))
    return torch.from_numpy(rgb.copy()).permute(2, 0, 1)


class HDF5TrajectoryDataset(Dataset):
    def __init__(self, config, partition='train'):
        self.config = copy.deepcopy(config)
        self.camera_keys = tuple(sorted(config['cameras']))
        if len(self.camera_keys) != 2 or len(set(config['cameras'].values())) != 2:
            raise ValueError('Configure exactly two distinct camera datasets')
        self.preprocessing = dict(version=1, camera_keys=list(self.camera_keys),
            cameras=config['cameras'], image=dict(size=[224, 224], color_order=config.get('color_order', 'rgb'),
            flip_vertical=bool(config.get('flip_vertical', False)), resize='PIL bilinear', representation='uint8 RGB'),
            n_obs_steps=2, wrench=copy.deepcopy(config['wrench']))
        WrenchObservationStream(self.preprocessing['wrench'])
        self.horizon = int(config.get('horizon', 9))
        self.n_obs_steps, self.action_start_index = 2, 1
        self.n_action_steps = self.horizon - self.action_start_index
        if self.n_action_steps < 1:
            raise ValueError('horizon must be at least two')
        self.action_representation = config['action_representation']
        if self.action_representation not in ('joint_position', 'ee_pose_delta'):
            raise ValueError('Use explicit joint_position or ee_pose_delta actions; absolute quaternion poses need a dedicated action adapter')
        self.action_clip = config.get('action_clip')
        self.episodes = []
        patterns = config['files'] if isinstance(config['files'], list) else [config['files']]
        paths = sorted({str(Path(p).resolve()) for pattern in patterns for p in glob.glob(pattern)})
        if not paths:
            raise FileNotFoundError(f'No HDF5 files match {patterns}')
        for path in paths:
            with h5py.File(path, 'r') as file:
                pattern = config.get('episode_group', '/')
                groups = ['/'] if pattern == '/' else []
                if pattern != '/':
                    parts = pattern.strip('/').split('/')
                    def select(name, node):
                        names = name.split('/')
                        if (isinstance(node, h5py.Group) and len(names) == len(parts)
                                and all(fnmatch.fnmatchcase(n, p) for n, p in zip(names, parts))):
                            groups.append(name)
                    file.visititems(select)
                groups.sort(key=lambda name: [int(p) if p.isdigit() else p for p in re.split(r'(\d+)', name)])
                for group in groups:
                    self._read_episode(path, group, file[group])
        if len(self.episodes) < 2:
            raise ValueError('Need at least two episodes for disjoint training and validation')
        dimensions = {ep['actions'].shape[1] for ep in self.episodes}
        if len(dimensions) != 1:
            raise ValueError('Action dimensions differ across episodes')
        self.action_dim = dimensions.pop()
        if self.action_clip is not None:
            lower, upper = np.broadcast_arrays(*[np.asarray(x) for x in self.action_clip])
            if lower.size not in (1, self.action_dim) or not np.isfinite([lower, upper]).all() or not (lower < upper).all():
                raise ValueError('action_clip must be finite [lower, upper], scalar or per action dimension')
        n = len(self.episodes)
        validation = config.get('validation_episodes')
        if validation is None:
            ratio = float(config.get('validation_ratio', .1))
            if not 0 < ratio < 1:
                raise ValueError('validation_ratio must lie between zero and one')
            count = max(1, min(n - 1, round(n * ratio)))
            validation = np.random.default_rng(config.get('split_seed', 61)).choice(n, count, replace=False).tolist()
        self.validation_episode_ids = sorted(validation)
        if not validation or len(set(validation)) != len(validation) or any(type(i) is not int or not 0 <= i < n for i in validation):
            raise ValueError('validation_episodes must contain distinct, valid episode indices')
        self.training_episode_ids = sorted(set(range(n)) - set(validation))
        if not self.training_episode_ids:
            raise ValueError('Training episodes are empty')
        self.frame_offsets = np.cumsum([0] + [len(ep['actions']) for ep in self.episodes])
        self.samples = [(ep, t) for ep in range(n) for t in range(len(self.episodes[ep]['actions']))]
        self.set_partition(partition)

    def _read_episode(self, path, group, source):
        actions = np.asarray(source[self.config['action_key']], dtype=np.float32)
        if actions.ndim != 2 or not len(actions) or not np.isfinite(actions).all():
            raise ValueError(f'{path}:{group}: actions must be finite [N, D]')
        wrench_config = self.preprocessing['wrench']
        wrench = np.asarray(source[wrench_config['source_key']])
        if wrench.ndim != 2 or len(wrench) != len(actions):
            raise ValueError('Wrench and action rows must be aligned; no implicit truncation/resampling')
        time_key = wrench_config.get('timestamp_key')
        timestamps = np.asarray(source[time_key]).reshape(-1) if time_key else np.arange(len(actions))
        if wrench_config['filter']['time_mode'] == 'timestamps' and not time_key:
            raise ValueError('timestamps mode requires a timestamp_key')
        if len(timestamps) != len(actions) or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
            raise ValueError('One strictly increasing timestamp is required per observation')
        for key in self.config['cameras'].values():
            if len(source[key]) != len(actions):
                raise ValueError(f'Camera {key} must be aligned to action rows before loading')
        stream = WrenchObservationStream(wrench_config)
        observations = [stream.step(w, t) for w, t in zip(wrench, timestamps)]
        histories, phases = zip(*observations)
        self.episodes.append(dict(path=path, group=group, actions=actions,
            wrench=np.stack(histories), phase=np.asarray(phases, dtype=np.int64), timestamps=timestamps))

    def set_partition(self, partition):
        ids = {'train': self.training_episode_ids, 'val': self.validation_episode_ids, 'all': range(len(self.episodes))}[partition]
        allowed = set(ids)
        self.indices = [i for i, (ep, _) in enumerate(self.samples) if ep in allowed]
        self.partition = partition
        return self

    def get_validation_dataset(self):
        return copy.copy(self).set_partition('val')

    def __len__(self):
        return len(self.indices)

    def frame_rgb(self, episode, index):
        ep = self.episodes[episode]
        with h5py.File(ep['path'], 'r') as file:
            group = file[ep['group']]
            return torch.stack([image_tensor(group[self.config['cameras'][key]][index],
                color_order=self.preprocessing['image']['color_order'],
                flip_vertical=self.preprocessing['image']['flip_vertical']) for key in self.camera_keys])

    def sample_indices(self, episode, current):
        size = len(self.episodes[episode]['actions'])
        raw = np.arange(current - 1, current - 1 + self.horizon)
        return np.clip(raw, 0, size - 1), (raw >= 0) & (raw < size)

    def __getitem__(self, index):
        ep_id, current = self.samples[self.indices[index]]
        ep = self.episodes[ep_id]
        rows, valid = self.sample_indices(ep_id, current)
        rgb = torch.stack([self.frame_rgb(ep_id, int(t)) for t in rows[:2]]).float() / 255
        obs = {key: rgb[:, i] for i, key in enumerate(self.camera_keys)}
        obs.update(wrench=torch.from_numpy(ep['wrench'][rows[:2]]),
                   contact_phase=torch.from_numpy(ep['phase'][rows[:2]]))
        return dict(obs=obs, action=torch.from_numpy(ep['actions'][rows]),
                    action_valid=torch.from_numpy(valid), episode=ep_id)

    def get_normalizer(self):
        normalizer = LinearNormalizer()
        normalizer.fit(dict(
            action=np.concatenate([self.episodes[i]['actions'] for i in self.training_episode_ids]),
            wrench=np.concatenate([self.episodes[i]['wrench'][:, -1] for i in self.training_episode_ids])),
            mode='gaussian', last_n_dims=1)
        return normalizer
