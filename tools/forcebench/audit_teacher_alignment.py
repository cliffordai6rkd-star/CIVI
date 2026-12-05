"""Audit released videos/numbers, saved caches, and actual teacher inference."""
import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'third_party/forcebench')]

import av
import h5py
import numpy as np
import pyarrow.parquet as pq
import torch
from diffusers import DDIMScheduler

from diffusion_policy.common.wrench_stream import WrenchObservationStream
from diffusion_policy.dataset.hdf5_dataset import image_tensor
from diffusion_policy.training.policy_models import TeacherPolicy, sample_action
from teacher_server import TeacherSession
from forcebench.policy_api import PolicyObservation


def difference(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return dict(max_abs=float(np.max(np.abs(a-b))), rmse=float(np.sqrt(np.mean((a-b)**2))))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    ckpt = torch.load(args.run/'teacher/best.pt', map_location='cpu', weights_only=True, mmap=True)
    meta = torch.load(args.run/'data/metadata.pt', map_location='cpu', weights_only=True, mmap=True)
    aux = torch.load(args.run/'data/auxiliary.pt', map_location='cpu', weights_only=True, mmap=True)['wrench']
    rgb_cache = torch.load(args.run/'data/raw_rgb.pt', map_location='cpu', weights_only=True, mmap=True)['rgb']
    features = torch.load(args.run/'data/raw_features.pt', map_location='cpu', weights_only=True, mmap=True)['z']
    ready = json.loads((args.run/'data/ready.json').read_text())
    source = ROOT/'data/forcebench_weight_sort/source/tasks/weight_sort'
    report = dict(checkpoint_step=ckpt['optimizer_step'], scope='offline alignment; no success-rate evaluation',
                  numeric=[], videos=[], model=[])
    selected = {}
    offset = 0
    selected_episodes = {0,32,57,87,124,157,193,199}
    for ep in ready['episodes']:
        ep_id, n = ep['index'], ep['frames']
        name = f'episode_{ep_id:06d}'
        table = pq.read_table(source/'data/chunk-000'/f'{name}.parquet').to_pydict()
        with h5py.File(ep['path']) as h:
            wrench, timestamps, actions = h['wrench'][:], h['timestamp'][:], h['actions'][:]
            numeric_equal = all(np.array_equal(h[key][:], np.asarray(table[orig], dtype=h[key].dtype))
                                for key, orig in [('wrench','eef_wrench'),('actions','actions'),('state','state'),('timestamp','timestamp')])
            original = WrenchObservationStream(ckpt['metadata']['observation_preprocessing']['wrench'])
            live = WrenchObservationStream(ckpt['metadata']['observation_preprocessing']['wrench'])
            cache_max, clock_max, phase_mismatches = 0., 0., 0
            live_windows = deque(maxlen=2)
            close = np.flatnonzero(actions[:,6] < 0)
            picks = sorted(set([0,n//3,n//2,n-1] + ([int(close[0])] if len(close) else []))) if ep_id in selected_episodes else []
            for t in range(n):
                training, phase = original.step(wrench[t], timestamps[t])
                online, online_phase = live.step(wrench[t], t/15.)
                cache_max = max(cache_max, float(np.max(np.abs(training-aux[offset+t,:,:6].numpy()))))
                assert phase == int(aux[offset+t,-1,6])
                clock_max = max(clock_max, float(np.max(np.abs(training-online))))
                phase_mismatches += int(phase != online_phase)
                live_windows.append((online.copy(),online_phase))
                if len(live_windows)==1:live_windows.append(live_windows[0])
                if t in picks:
                    rows = [max(0,t-1),t]
                    images = torch.stack([torch.stack([image_tensor(h[k][i]) for k in ['image','wrist_image']]) for i in rows])
                    assert torch.equal(images,rgb_cache[offset+np.asarray(rows)])
                    assert meta['windows'][offset+t].tolist() == [offset+i for i in rows]
                    selected[(ep_id,t)] = dict(global_index=offset+t, images=images,
                        wrench=torch.from_numpy(np.stack([x[0] for x in live_windows]))[None],
                        phase=torch.tensor([[x[1] for x in live_windows]]), raw=wrench[t], state=h['state'][t],
                        target=actions[t])
            report['numeric'].append(dict(episode=ep_id,frames=n,source_hdf5_equal=numeric_equal,
                saved_wrench_cache_max_abs=cache_max,fixed_clock_wrench_max_abs=clock_max,phase_mismatches=phase_mismatches))
            if picks:
                for camera in ['image','wrist_image']:
                    video=source/'videos/chunk-000'/camera/f'{name}.mp4'
                    worst=0; pts=[]; count=0
                    with av.open(str(video)) as container:
                        for frame in container.decode(video=0):
                            pts.append(float(frame.pts*frame.time_base))
                            if count in picks:
                                decoded=frame.to_ndarray(format='rgb24')
                                worst=max(worst,int(np.max(np.abs(decoded.astype(int)-h[camera][count].astype(int)))))
                            count+=1
                    report['videos'].append(dict(episode=ep_id,camera=camera,frames=count,
                        sampled_frames=picks,decoded_hdf5_pixel_max_abs=worst,
                        pts_timestamp_max_seconds=float(np.max(np.abs(np.asarray(pts)-timestamps))) if count==n else None))
        offset+=n
        if ep_id%25==0:print('NUMERIC',ep_id,flush=True)
    (args.output/'offline_data.json').write_text(json.dumps(report,indent=2)+'\n')
    print('DATA_DONE',len(report['numeric']),len(report['videos']),flush=True)
    policy=TeacherPolicy(ckpt['metadata'])
    policy.load_state_dict(ckpt['ema_model'],strict=True)
    policy=policy.cuda().eval().requires_grad_(False)
    native=policy.native
    report['normalizer_buffers_equal']=all(torch.equal(v.cpu(),native.normalizer.state_dict()[k].cpu()) for k,v in meta['normalizer_state'].items())
    report['scheduler_config_equal']=all(native.noise_scheduler.config[k]==v for k,v in meta['scheduler_config'].items())
    for (ep_id,t),item in selected.items():
        ids=meta['windows'][item['global_index']]
        cached=features[ids][None].cuda()
        auxiliary=aux[ids][None].cuda()
        images=item['images'].cuda().float()/255
        obs={key:images[:,i][None] for i,key in enumerate(native.image_keys)}
        obs.update(wrench=item['wrench'].cuda(),contact_phase=item['phase'].cuda())
        cached_obs={key:cached[:,:,i] for i,key in enumerate(native.image_keys)}
        cached_obs.update(wrench=auxiliary[...,:6],contact_phase=auxiliary[:,:,-1,6].long())
        with torch.autocast('cuda',dtype=torch.bfloat16):
            training_context=policy.context(cached,auxiliary)
            training_wrench=native._latest_normalized_wrench.clone()
            live_context=native._encode_context(obs,apply_curriculum_mask=False)
            live_wrench=native._latest_normalized_wrench.clone()
            scheduler=DDIMScheduler.from_config(meta['scheduler_config'])
            expected=sample_action(policy,scheduler,cached,torch.Generator(device='cuda').manual_seed(42),8,auxiliary)[:,1]
            same_cache=native.predict_action(cached_obs,generator=torch.Generator(device='cuda').manual_seed(42))['action'][:,0]
            # These are already decoded training videos: do not compress twice.
            session=TeacherSession(native,ckpt['metadata'],image_preprocessing='raw')
            # Prefill the exact pre-current state without running unused actions.
            if t:
                session.rollout_id='offline-audit';session.next_step=t
                session.generator=torch.Generator(device='cuda').manual_seed(42)
                # Reconstruct filter and debounce state from actual raw episode.
                ep_path=ready['episodes'][ep_id]['path']
                with h5py.File(ep_path) as h:
                    for j in range(t):
                        session.stream.step({'side':h['image'][j],'wrist':h['wrist_image'][j]},h['wrench'][j],j/15.)
                _,previous=native.obs_encoder._encode_dino(images[0])
                session.patches.append(previous)
            request=PolicyObservation(step=t,rollout_id='offline-audit',state=item['state'],
                main_image=item['images'][-1,0].permute(1,2,0).numpy(),
                wrist_image=item['images'][-1,1].permute(1,2,0).numpy(),
                eef_wrench=item['raw'],prompt='Weight Sort').canonical_request()
            served=session.infer(request)['actions']
        cpu=lambda x:x.float().cpu().numpy()
        row=dict(episode=ep_id,frame=t,context_dtype=str(training_context.dtype),
            normalized_wrench=difference(cpu(training_wrench),cpu(live_wrench)),
            cached_vs_raw_context=difference(cpu(training_context),cpu(live_context)),
            cached_train_vs_native_action=difference(cpu(expected),cpu(same_cache)),
            cached_train_vs_server_action=difference(cpu(expected),served),
            target=item['target'].tolist(),validation_action=cpu(expected)[0].tolist(),server_action=served[0].tolist())
        report['model'].append(row)
        print('MODEL',ep_id,t,'native',row['cached_train_vs_native_action'],'server',row['cached_train_vs_server_action'],flush=True)
    (args.output/'alignment.json').write_text(json.dumps(report,indent=2)+'\n')
    print('REPORT',str(args.output/'alignment.json'),flush=True)


if __name__=='__main__':main()
