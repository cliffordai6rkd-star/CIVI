"""Cache ImageNet ViT-B/16 patches of the exact RGB that the K4 student policy sees."""
import hashlib

import torch

from diffusion_policy.model.vision.imagenet_vit_patches import IMAGENET_VIT, ImageNetViTPatches

DINO_VIT = 'DINOv3 ViT-B/16'


def feature_storage(features):
    return features.cuda() if features.numel() * features.element_size() < 8 * 1024**3 else features


@torch.no_grad()
def load_rendered_features(directory, metadata, encoder_name, *, dino=None):
    if encoder_name not in (IMAGENET_VIT, DINO_VIT):
        raise ValueError(f'Unsupported student policy encoder: {encoder_name}')
    path = directory/('dino_rendered_features.pt' if encoder_name == DINO_VIT else 'imagenet_vit_b16_features.pt')
    rgb_path = directory/'fullpatch_rgb.pt'
    renderer = directory.parent/'renderer/best.pt'
    fingerprint = dict(encoder=encoder_name, renderer_sha256=hashlib.sha256(renderer.read_bytes()).hexdigest(),
                       rgb_size=rgb_path.stat().st_size, rgb_mtime=rgb_path.stat().st_mtime_ns)
    if path.is_file():
        cached = torch.load(path, mmap=True, weights_only=True)
        if cached['source'] == fingerprint:
            return feature_storage(cached['z'])
    source = torch.load(rgb_path, weights_only=True, mmap=True)
    assert torch.equal(source['frame_indices'], metadata['frame_indices'])
    rgb = source['rgb']
    frames = metadata['windows'].unique()
    if encoder_name == DINO_VIT:
        if dino is None:
            raise ValueError('DINO rendered features require the local pretrained backbone path')
        from transformers import AutoModel
        encoder = AutoModel.from_pretrained(str(dino), local_files_only=True).cuda().eval().requires_grad_(False)
        mean = torch.tensor([.485, .456, .406], device='cuda')[None, :, None, None]
        std = torch.tensor([.229, .224, .225], device='cuda')[None, :, None, None]
        first = 1 + int(getattr(encoder.config, 'num_register_tokens', 0))
        encode = lambda image: encoder(pixel_values=(image-mean)/std).last_hidden_state[:, first:]
    else:
        encoder = ImageNetViTPatches().cuda().eval()
        encode = encoder
    features = torch.zeros(len(rgb), 2, 196, 768, dtype=torch.float16)
    for batch_number, ids in enumerate(frames.split(24)):
        images = rgb[ids].flatten(0, 1).cuda().float().div_(255)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            patches = encode(images)
        features[ids] = patches.reshape(len(ids), 2, 196, 768).half().cpu()
        if batch_number % 50 == 0:
            print(encoder_name, 'policy features', 24*batch_number+len(ids), '/', len(frames), flush=True)
    from .policy_models import save
    save(path, dict(z=features, source=fingerprint))
    del encoder, features, patches
    torch.cuda.empty_cache()
    return feature_storage(torch.load(path, mmap=True, weights_only=True)['z'])
