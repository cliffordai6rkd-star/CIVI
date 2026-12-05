"""Fullpatch RGB renderer used by the independent-response student."""
import copy
import torch
from torch import nn
from torch.nn import functional as F

GRID, VIEWS, LIMIT = 14, 2, 0.08
RGB_CLIP_ONLY = 'fullpatch_rgb_clip_only'


class FullpatchRenderer(nn.Module):
    """Frozen teacher force conditioning and a learned 16x16 RGB residual per patch."""

    def __init__(self, teacher, *, bounded_residual=True):
        super().__init__()
        self.bounded_residual = bounded_residual
        encoder = teacher.obs_encoder
        self.wrench_projection = copy.deepcopy(encoder.wrench_projection)
        self.force_encoder = copy.deepcopy(encoder.force_encoder)
        self.register_buffer("wrench_position", encoder.wrench_position.detach().clone())
        self.register_buffer("obs_position", encoder.obs_position.detach().clone())
        self.register_buffer("force_modality", encoder.force_modality.detach().clone())
        self.wrench_projection.requires_grad_(False)
        self.force_encoder.requires_grad_(False).eval()
        self.image_in = nn.Linear(768, 256)
        self.camera = nn.Parameter(torch.zeros(VIEWS, 1, 256))
        self.attn = nn.TransformerEncoderLayer(256, 4, 512, dropout=0., batch_first=True, norm_first=True)
        self.cross_q = nn.LayerNorm(256)
        self.cross_k = nn.LayerNorm(256)
        self.cross = nn.MultiheadAttention(256, 4, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
        self.spatial = nn.Parameter(torch.empty(1, GRID*GRID, 256))
        nn.init.normal_(self.spatial, std=.02)
        self.delta = nn.Linear(256, 3 * 4 * 4)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        # Preserve the seed-61 initialization sequence of the running fullpatch jobs.
        self.delta = nn.Linear(256, 3 * 16 * 16)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def train(self, mode=True):
        super().train(mode)
        self.force_encoder.eval()
        return self

    def forward(self, images, native, wrench, gate, cached_base=None):
        selected = gate.nonzero(as_tuple=True)
        if not len(selected[0]):
            return images
        feature = self.wrench_projection(wrench[selected])
        feature = feature + self.wrench_position[0, 0] + self.obs_position[0, selected[1]] + self.force_modality[0, 0]
        force, _ = self.force_encoder(feature)
        q = self.image_in(native[selected]) + self.camera
        q = self.attn(q.flatten(0, 1) + self.spatial)
        force = force.repeat_interleave(2, dim=0)
        q = q + self.cross(self.cross_q(q), self.cross_k(force), force, need_weights=False)[0]
        q = q + self.ffn(q)
        patches = self.delta(q).transpose(1, 2).reshape(-1, 768, 14, 14)
        residual = F.pixel_shuffle(patches, 16).float()
        if self.bounded_residual:
            residual = residual.tanh()
        # In linear mode this scale preserves the initial slope without capping amplitude.
        residual = residual * LIMIT
        rendered = images.clone()
        rendered[selected] = (images[selected] + residual.reshape_as(images[selected])).clamp(0, 1)
        return rendered


def load_model(teacher, path):
    from .independent_response_mask import ResponseMaskedRenderer
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    architecture = checkpoint['architecture']
    model = FullpatchRenderer(teacher, bounded_residual=architecture != RGB_CLIP_ONLY)
    if architecture == 'fullpatch_independent_response':
        model = ResponseMaskedRenderer(model, spatial_average=checkpoint.get('spatial_average', False))
    elif architecture not in ('fullpatch', RGB_CLIP_ONLY):
        raise ValueError(f'Unsupported renderer architecture {architecture}')
    model.load_state_dict(checkpoint['state'], strict=True)
    return model.to(next(teacher.parameters()).device).eval().requires_grad_(False)
