"""Frozen ImageNet ViT patches for the RGB action policy."""
import torch
from torch import nn
from torchvision.models import ViT_B_16_Weights, vit_b_16


IMAGENET_VIT = 'torchvision/vit_b_16/IMAGENET1K_V1'


class ImageNetViTPatches(nn.Module):
    def __init__(self):
        super().__init__()
        weights = ViT_B_16_Weights.IMAGENET1K_V1
        self.backbone = vit_b_16(weights=weights).eval().requires_grad_(False)
        transforms = weights.transforms()
        self.register_buffer('mean', torch.tensor(transforms.mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(transforms.std).view(1, 3, 1, 1))

    @torch.no_grad()
    def cls_and_patches(self, rgb):
        if tuple(rgb.shape[1:]) != (3, 224, 224):
            raise ValueError('Expected RGB at the renderer resolution of 224 x 224')
        # Keep the full camera field of view used in training and online inference.
        x = self.backbone.conv_proj((rgb - self.mean) / self.std)
        patches = x.flatten(2).transpose(1, 2)
        cls = self.backbone.class_token.expand(len(rgb), -1, -1)
        tokens = self.backbone.encoder(torch.cat((cls, patches), dim=1))
        return tokens[:, :1], tokens[:, 1:]

    def forward(self, rgb):
        return self.cls_and_patches(rgb)[1]
