"""Fit an independent response mask using same-partition counterfactual wrench donors."""
import torch
import numpy as np
from torch.nn import functional as F
from .response import targets
from diffusion_policy.model.vision.independent_response_mask import IndependentResponseMask

SEED = 61
EPOCHS = 24


@torch.no_grad()
def make_targets(teacher, data, rows, basis, donor_count):
    labels = []
    for ids in rows.split(16):
        native = data['z'][data['windows'][ids]].cuda().float()
        gate = data['gate'][ids].cuda()
        def encode(source):
            ctx = targets(teacher, native, data['wrench'][source].cuda(), gate)
            return ctx.view(len(ids), 2, 2, 196, 256)[:, -1]
        real = encode(ids)
        responses = []
        for donors in data['donors'][ids, :donor_count].T:
            assert (data['ep'][ids] != data['ep'][donors]).all()
            responses.append(((real - encode(donors)) @ basis).norm(dim=-1))
        labels.append(torch.stack(responses, dim=1).view(len(ids), donor_count, 2, 14, 14).cpu())
    return torch.cat(labels)


def spatial_score(prediction, target):
    x, y = prediction.flatten(2), target.flatten(2)
    x0, y0 = x - x.mean(-1, keepdim=True), y - y.mean(-1, keepdim=True)
    correlation = F.cosine_similarity(x0, y0, dim=-1)
    overlap = y.topk(20).indices.unsqueeze(-1).eq(x.topk(20).indices.unsqueeze(-2)).any(-1).float().mean(-1)
    mse = (x-y).square().mean(-1)
    return {view: dict(mse=mse[:, i].mean().item(), spatial_pearson=correlation[:, i].mean().item(),
                       top20_recall=overlap[:, i].mean().item())
            for i, view in enumerate(('side', 'wrist'))}


def fit_response_head(teacher, data, basis):
    tr, va = data['train'], data['val']
    assert not set(data['ep'][tr].tolist()).intersection(data['ep'][va].tolist())
    for rows in (tr, va):
        assert torch.isin(data['donors'][rows], rows).all()
    teacher.eval()
    # Fixed donors are known only for generating training labels and scoring the held-out frames.
    raw_train = make_targets(teacher, data, tr, basis, 3)
    raw_val = make_targets(teacher, data, va, basis, 1)[:, 0]
    # torch.quantile rejects tensors with more than 2**24 elements; larger
    # demonstration sets require the same exact percentile on the CPU.
    values = raw_train.flatten()
    scale = (float(np.quantile(values.numpy(), .99)) if values.numel() > 2**24
             else torch.quantile(values, .99).item())
    train = (raw_train / scale).clamp(0, 1).mean(1).cuda()
    val = (raw_val / scale).clamp(0, 1).cuda()
    torch.manual_seed(SEED)
    head = IndependentResponseMask().cuda()
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.001)
    def inputs(ids):
        x = torch.cat([head.downsample(data['rgb'][data['windows'][r, -1]].cuda().float()/255)
                       for r in ids.split(32)])
        return x, data['wrench'][ids, -1].cuda()
    rgb, wrench = inputs(tr)
    vrgb, vwrench = inputs(va)
    history = []
    for epoch in range(EPOCHS):
        total = 0.
        for ids in torch.randperm(len(tr)).split(64):
            pred = head.patch_map(rgb[ids], wrench[ids])
            loss = F.mse_loss(pred, train[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += len(ids) * loss.item()
        history.append(total / len(tr))
    head.eval()
    with torch.no_grad():
        pred = head.patch_map(vrgb, vwrench)
        wrong = head.patch_map(vrgb, data['wrench'][data['donors'][va, 0], -1].cuda())
        template = train.mean(0, keepdim=True).expand_as(val)
        scores = {k: spatial_score(v, val) for k, v in (
            ('independent_head', pred), ('same_image_donor_wrench', wrong), ('train_camera_template', template))}
    result = dict(seed=SEED, epochs=EPOCHS, train_count=len(tr), val_count=len(va),
                  train_episode_ids=data['ep'][tr].unique().tolist(), val_episode_ids=data['ep'][va].unique().tolist(),
                  train_scale_p99=scale, train_loss=history, parameters=sum(p.numel() for p in head.parameters()),
                  inputs='Raw RGB averaged to 56x56 and normalized real 20x6 wrench history; own CNN and GRU',
                  supervision='Fixed rank32 paired response norm at current slot. Three training donors averaged after normalization; one held-out donor',
                  mask='Clamp at training p99; learned sigmoid; bilinear to 224x224; multiply post-clamp Fullpatch RGB residual before uint8',
                  validation=scores)
    return head, result, dict(rows=va, target=val.cpu(), prediction=pred.cpu(), raw_response=raw_val)
