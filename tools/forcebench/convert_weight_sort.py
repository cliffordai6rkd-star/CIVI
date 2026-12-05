"""Convert the released 15 Hz Weight Sort export to aligned HDF5 episodes."""
import argparse
import json
from pathlib import Path
import os
import time

import av
import h5py
import numpy as np
import pyarrow.parquet as pq


def convert(source, output, index):
    name = f'episode_{index:06d}'
    parquet = source / 'data/chunk-000' / f'{name}.parquet'
    arrays = pq.read_table(parquet, columns=['state', 'actions', 'eef_wrench', 'timestamp', 'frame_index', 'episode_index']).to_pydict()
    state, action, wrench = (np.asarray(arrays[k], dtype=np.float32) for k in ('state', 'actions', 'eef_wrench'))
    timestamp = np.asarray(arrays['timestamp'], dtype=np.float64)
    n = len(action)
    if state.shape != (n, 7) or action.shape != (n, 7) or wrench.shape != (n, 6):
        raise ValueError(f'{name}: invalid numerical shapes')
    if not np.isfinite(state).all() or not np.isfinite(action).all() or not np.isfinite(wrench).all():
        raise ValueError(f'{name}: nonfinite values')
    if not np.array_equal(arrays['frame_index'], np.arange(n)) or not np.all(np.asarray(arrays['episode_index']) == index):
        raise ValueError(f'{name}: frame or episode index mismatch')
    if np.any(np.diff(timestamp) <= 0):
        raise ValueError(f'{name}: timestamps not increasing')
    dst = output / f'{name}.h5'
    if dst.exists():
        with h5py.File(dst) as f:
            if f.attrs.get('complete') == 1 and f['actions'].shape == (n, 7):
                return
        raise ValueError(f'{dst}: incomplete existing file')
    tmp = output / f'{name}.partial'
    with h5py.File(tmp, 'w') as f:
        f.create_dataset('state', data=state)
        f.create_dataset('actions', data=action)
        f.create_dataset('wrench', data=wrench)
        f.create_dataset('timestamp', data=timestamp)
        for camera in ('image', 'wrist_image'):
            path = source / 'videos/chunk-000' / camera / f'{name}.mp4'
            target = f.create_dataset(camera, shape=(n, 224, 224, 3), dtype='u1', chunks=(1, 224, 224, 3), compression='lzf')
            with av.open(str(path)) as container:
                count = 0
                for frame in container.decode(video=0):
                    if count >= n:
                        raise ValueError(f'{path}: video has more frames than numeric data')
                    rgb = frame.to_ndarray(format='rgb24')
                    if rgb.shape != (224, 224, 3):
                        raise ValueError(f'{path}: invalid frame {count}')
                    target[count] = rgb
                    count += 1
                if count != n:
                    raise ValueError(f'{path}: got {count} frames, expected {n}')
        f.attrs['action_semantics'] = 'absolute TCP xyz, roll pitch yaw, gripper target'
        f.attrs['wrench_semantics'] = 'wrist-hand joint reaction, joint frame, no gravity compensation'
        f.attrs['source_dataset_revision'] = 'f71f06cde9d0337fce67321ea1ec5c8f90097314'
        f.attrs['episode_index'] = index
        f.attrs['complete'] = 1
    os.replace(tmp, dst)
    print(json.dumps({'episode': index, 'frames': n, 'file': str(dst)}), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=200)
    parser.add_argument('--wait-seconds', type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    info = json.loads((args.source / 'meta/info.json').read_text())
    if info['fps'] != 15 or info['total_episodes'] != 200:
        raise ValueError('Unexpected Weight Sort dataset metadata')
    for index in range(args.episodes):
        name = f'episode_{index:06d}'
        required = [args.source/'data/chunk-000'/f'{name}.parquet',
                    *(args.source/'videos/chunk-000'/camera/f'{name}.mp4' for camera in ('image', 'wrist_image'))]
        deadline = time.monotonic() + args.wait_seconds
        while not all(path.is_file() for path in required):
            if time.monotonic() >= deadline:
                raise FileNotFoundError(f'Missing source files: {[str(p) for p in required if not p.is_file()]}')
            time.sleep(5)
        convert(args.source, args.output, index)


if __name__ == '__main__':
    main()
