"""Cache ImageNet ViT-B/16 patches of the exact RGB that the K4 student policy sees."""
import hashlib

import torch

from diffusion_policy.model.vision.imagenet_vit_patches import IMAGENET_VIT, ImageNetViTPatches


@torch.no_grad()
def load_rendered_features(directory, metadata, encoder_name):
    if encoder_name != IMAGENET_VIT:
        raise ValueError(f'Unsupported student policy encoder: {encoder_name}')
    path = directory/'imagenet_vit_b16_features.pt'
    rgb_path = directory/'fullpatch_rgb.pt'
    renderer = directory.parent/'renderer/best.pt'
    fingerprint = dict(encoder=encoder_name, renderer_sha256=hashlib.sha256(renderer.read_bytes()).hexdigest(),
                       rgb_size=rgb_path.stat().st_size, rgb_mtime=rgb_path.stat().st_mtime_ns)
    if path.is_file():
        cached = torch.load(path, mmap=True, weights_only=True)
        if cached['source'] == fingerprint:
            return cached['z'].cuda()
    source = torch.load(rgb_path, weights_only=True, mmap=True)
    assert torch.equal(source['frame_indices'], metadata['frame_indices'])
    rgb = source['rgb']
    frames = metadata['windows'].unique()
    encoder = ImageNetViTPatches().cuda().eval()
    features = torch.zeros(len(rgb), 2, 196, 768, dtype=torch.float16)
    for batch_number, ids in enumerate(frames.split(24)):
        images = rgb[ids].flatten(0, 1).cuda().float().div_(255)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            patches = encoder(images)
        features[ids] = patches.reshape(len(ids), 2, 196, 768).half().cpu()
        if batch_number % 50 == 0:
            print('ImageNet policy features', 24*batch_number+len(ids), '/', len(frames), flush=True)
    tmp = path.with_suffix('.tmp')
    torch.save(dict(z=features, source=fingerprint), tmp)
    tmp.replace(path)
    del encoder, features, patches
    torch.cuda.empty_cache()
    return torch.load(path, mmap=True, weights_only=True)['z'].cuda()
