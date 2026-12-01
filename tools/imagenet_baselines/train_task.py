"""Train one ImageNet baseline on its assigned 4090, sharing frame features between methods."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys

from experiment import ENCODER, METHODS, ORIGINAL, REMOTE, TASKS, WEIGHTS_SHA256, read, run_path, write


def cache(task):
    import torch
    from diffusion_policy.model.vision.imagenet_vit_patches import ImageNetViTPatches
    from baseline_model import save
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    source, dest = ORIGINAL/'data'/task, REMOTE/'data'/task
    old = read(source/'ready.json')
    meta = torch.load(source/'metadata.pt', weights_only=True)
    assert meta['task'] == task and meta['validation_episode_ids'] == [17,19,23,36,37]
    assert len(set(meta['training_episode_ids'])) == 45
    assert set(meta['training_episode_ids']).isdisjoint(meta['validation_episode_ids'])
    rgb_path = read(source/'features_ready.json')['raw_rgb']
    raw = torch.load(rgb_path, mmap=True, weights_only=True)
    rgb = raw['rgb']
    assert rgb.shape == (len(meta['frame_indices']),2,3,224,224) and rgb.dtype == torch.uint8
    if 'frame_indices' in raw:
        assert torch.equal(raw['frame_indices'], meta['frame_indices'])
    golden = torch.load(source/'feature_reference.pt', weights_only=True)
    assert torch.equal(rgb[golden['indices']], golden['rgb'])
    path = Path(torch.hub.get_dir())/'checkpoints/vit_b_16-c867db91.pth'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == WEIGHTS_SHA256
    model = ImageNetViTPatches().cuda().eval()
    cls = torch.empty((len(rgb),2,1,768), dtype=torch.float16)
    patches = torch.empty((len(rgb),2,196,768), dtype=torch.float16)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for start in range(0,len(rgb),24):
            pixels = rgb[start:start+24].flatten(0,1).cuda().float()/255
            c,p = model.cls_and_patches(pixels)
            cls[start:start+24] = c.reshape(-1,2,1,768).half().cpu()
            patches[start:start+24] = p.reshape(-1,2,196,768).half().cpu()
    for path,tensor in [('cls_features.pt',cls),('raw_features.pt',patches)]:
        assert all(torch.isfinite(part).all() for part in tensor.split(48))
        save(dest/path, dict(z=tensor,policy_visual_encoder=ENCODER))
    indices=golden['indices']
    save(dest/'reference.pt', dict(indices=indices,cls=cls[indices],patch=patches[indices]))
    save(dest/'metadata.pt',dict(**meta, policy_visual_encoder=ENCODER))
    shutil.copyfile(source/'wrench.pt', dest/'wrench.pt')
    old.pop('raw_patch_source',None)
    write(dest/'ready.json', dict(**{k:v for k,v in old.items() if k!='raw_rgb_source'},
           raw_rgb_source=rgb_path,policy_visual_encoder=ENCODER))
    write(dest/'features_ready.json',dict(frames=len(rgb),policy_visual_encoder=ENCODER,weights_sha256=WEIGHTS_SHA256))
    print('FEATURES_READY',task,len(rgb),flush=True)


def train(task,method):
    data=REMOTE/'data'/task
    data.mkdir(parents=True,exist_ok=True)
    out=run_path(REMOTE/'outputs',task,method)
    out.mkdir(parents=True,exist_ok=True)
    with (data/'cache.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (data/'features_ready.json').exists():
            subprocess.run([sys.executable,'-u',__file__,task,'cache'],check=True)
        assert read(data/'features_ready.json')['policy_visual_encoder'] == ENCODER
    shutil.copyfile(data/'ready.json',out/'data_ready.json')
    with (out/'training.log').open('a') as log:
        subprocess.run([sys.executable,'-u',str(REMOTE/'train_baseline.py'),'--data',str(data),
                        '--out',str(out),'--method',method],stdout=log,stderr=subprocess.STDOUT,check=True)
    assert (out/'complete.json').is_file()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('task',choices=TASKS)
    p.add_argument('method',choices=(*METHODS,'cache'))
    a=p.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(TASKS.index(a.task)),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                      PYTHONPATH=os.pathsep.join(map(str,(REMOTE,REMOTE/'vendor'))))
    sys.path[:0]=[str(REMOTE),str(REMOTE/'vendor')]
    if a.method=='cache':
        cache(a.task)
    else:
        train(a.task,a.method)
