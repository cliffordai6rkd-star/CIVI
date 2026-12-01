"""Predict a wrench-response mask from RGB and normalized wrench history."""
import torch
from torch import nn
from torch.nn import functional as F


class IndependentResponseMask(nn.Module):
    def __init__(self):
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
        )
        self.force = nn.GRU(6, 24, batch_first=True)
        self.view = nn.Embedding(2, 8)
        axis = torch.linspace(-1, 1, 14)
        self.register_buffer('coordinates', torch.stack(torch.meshgrid(axis, axis, indexing='ij')))
        self.readout = nn.Sequential(
            nn.Conv2d(66, 32, 3, padding=1), nn.GroupNorm(4, 32), nn.SiLU(),
            nn.Conv2d(32, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 1, 1),
        )

    @staticmethod
    def downsample(rgb):
        return F.avg_pool2d(rgb.flatten(0, 1), 4).unflatten(0, (len(rgb), 2))

    def patch_map(self, rgb56, wrench):
        count = len(wrench)
        visual = self.image(rgb56.flatten(0, 1) * 2 - 1)
        _, force = self.force(wrench)
        force = force[-1].repeat_interleave(2, dim=0)
        views = self.view.weight.repeat(count, 1)
        conditioning = torch.cat((force, views), dim=1)[:, :, None, None].expand(-1, -1, 14, 14)
        coords = self.coordinates.expand(2 * count, -1, -1, -1)
        fused = torch.cat((visual, conditioning, coords), dim=1)
        return self.readout(fused).sigmoid().reshape(count, 2, 14, 14)

    def forward(self, rgb, wrench):
        patches = self.patch_map(self.downsample(rgb), wrench)
        return F.interpolate(patches.float(), size=rgb.shape[-2:], mode='bilinear',
                             align_corners=False).unsqueeze(2)


class ResponseMaskedRenderer(nn.Module):
    def __init__(self, renderer, spatial_average=False, *, mask=None):
        super().__init__()
        self.renderer = renderer
        self.mask = mask if mask is not None else IndependentResponseMask()
        self.spatial_average = spatial_average

    def forward(self, images, native, wrench, gate):
        if not gate.any():
            return images
        original = images[gate]
        rendered = self.renderer(images, native, wrench, gate)[gate]
        # Fit and serve the small mask network with the same precision.
        with torch.autocast(device_type=images.device.type, enabled=False):
            weight = self.mask(original.float(), wrench[gate].float())
            if self.spatial_average:
                weight = weight.mean(dim=(-2, -1), keepdim=True)
        output = images.clone()
        output[gate] = original + weight * (rendered - original)
        return output
