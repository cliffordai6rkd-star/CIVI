"""Contact-only fullpatch distillation data and response targets, from the K4 experiment."""
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from diffusion_policy.model.vision.wrench_preprocessing import WrenchPreprocessor
CHECKPOINT = None
SEED = 61
LIMIT = 0.08
GRID = 14
VIEWS = 2
START = time.monotonic()


def report(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")

def save(path, data):
    partial = path.with_suffix(".tmp")
    with partial.open("wb") as stream:
        torch.save(data, stream)
    partial.replace(path)

def clock():
    return round(time.monotonic() - START, 1)

def batches(rows, batch, seed=None):
    if seed is not None:
        rows = np.random.default_rng(seed).permutation(rows)
    for start in range(0, len(rows), batch):
        yield rows[start:start + batch]

def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16)

def camera_dict(images, teacher):
    return {key: images[:, :, i] for i, key in enumerate(teacher.image_keys)}

def patch_dict(patches, teacher):
    return {key: patches[:, :, i] for i, key in enumerate(teacher.image_keys)}

def inputs(data, rows, donors=0):
    frames = data["windows"][rows]
    images = data["rgb"][frames].cuda().float().div_(255)
    latent = data["z"][frames].cuda()
    normalized = data["wrench"][rows].cuda()
    gate = data["gate"][rows].cuda()
    alternate = [data["wrench"][data["donors"][rows, i]].cuda() for i in range(donors)]
    return images, latent, normalized, gate, alternate

@torch.no_grad()
def targets(teacher, latent, wrench, gate):
    return teacher.obs_encoder(images=patch_dict(latent, teacher), wrench_history=wrench,
                               fusion_gate=gate, precomputed_patches=True).float()

def context(teacher, images, grad=False):
    return teacher.obs_encoder.encode_image_context(camera_dict(images, teacher), input_grad=grad).float()

def mask_context(ctx, gate):
    return ctx.reshape(*gate.shape, -1, ctx.shape[-1])[gate]

class ResponseBottleneck(nn.Module):
    """Frozen shared encoder and decoder fit on training teacher contexts."""

    def __init__(self, basis, response_scale):
        super().__init__()
        self.register_buffer("basis", basis)
        self.register_buffer("response_scale", response_scale)

    def encode(self, residual):
        return residual @ self.basis

    def reconstruct(self, residual):
        return self.encode(residual) @ self.basis.T

@torch.no_grad()
def fit_bottleneck(out, teacher, data, rank):
    response_cov = torch.zeros(256, 256, device="cuda")
    residual_cov = torch.zeros_like(response_cov)
    for ids in batches(data["train"].numpy(), 24):
        images, z, w, gate, alt = inputs(data, ids, 1)
        with amp():
            raw = context(teacher, images)
            correct = targets(teacher, z, w, gate)
            wrong = targets(teacher, z, alt[0], gate)
        response = mask_context(correct - wrong, gate).reshape(-1, 256)
        residual = mask_context(correct - raw, gate).reshape(-1, 256)
        response_cov.addmm_(response.T, response)
        residual_cov.addmm_(residual.T, residual)
    covariance = response_cov / response_cov.trace() + residual_cov / residual_cov.trace()
    _, vectors = torch.linalg.eigh(covariance)
    basis = vectors[:, -rank:].contiguous()
    retained_response = (basis.T @ response_cov @ basis).trace() / response_cov.trace()
    retained_residual = (basis.T @ residual_cov @ basis).trace() / residual_cov.trace()
    scale = (rank / 256) / retained_response
    save(out / "bottleneck.pt", dict(basis=basis.cpu(), response_scale=scale.cpu()))
    stats = dict(rank=rank, train_response_energy_retained=retained_response.item(),
                 train_context_residual_energy_retained=retained_residual.item(),
                 response_loss_scale=scale.item())
    report(out / "bottleneck.json", stats)
    print("Bottleneck fit", stats, clock(), flush=True)
    return ResponseBottleneck(basis, scale).eval()
