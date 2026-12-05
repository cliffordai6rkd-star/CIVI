"""Bounded, disposable benchmark of the actual renderer objective on 1/N GPUs.

Uses a sampled cache of real Weight Sort windows, a frozen teacher and the
saved renderer/AdamW state. Never writes a production training checkpoint.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from diffusion_policy.training import response as base
from diffusion_policy.training.policy_models import TeacherPolicy
from diffusion_policy.model.vision.response_renderer import FullpatchRenderer
from diffusion_policy.model.vision.independent_response_mask import IndependentResponseMask, ResponseMaskedRenderer


class Objective(nn.Module):
    """Same response + .1 absolute context + pixel loss as distill.py."""
    def __init__(self, teacher, renderer, bottleneck):
        super().__init__()
        self.teacher, self.renderer, self.bottleneck = teacher, renderer, bottleneck

    def train(self, mode=True):
        super().train(mode)
        self.teacher.eval()
        self.renderer.mask.eval()
        return self

    def forward(self, images, z, w, gate, other):
        with torch.no_grad():
            target = base.mask_context(base.targets(self.teacher, z, w, gate), gate)
            delta = target - base.mask_context(base.targets(self.teacher, z, other, gate), gate)
        real, wrong = self.renderer(images, z, w, gate), self.renderer(images, z, other, gate)
        c = base.mask_context(base.context(self.teacher, real, grad=True), gate)
        other_c = base.mask_context(base.context(self.teacher, wrong, grad=True), gate)
        response = self.bottleneck.encode(c-other_c-delta).square().mean()*self.bottleneck.response_scale
        absolute = F.mse_loss(c, target)
        pixel = F.mse_loss(real[gate], images[gate])
        loss = response + .1*absolute + pixel
        return loss, torch.stack((loss.detach(), response.detach(), absolute.detach(), pixel.detach()))

    @torch.no_grad()
    def validation(self, images, z, w, gate, other):
        target = base.mask_context(base.targets(self.teacher, z, w, gate) -
                                   base.targets(self.teacher, z, other, gate), gate)
        contexts = [base.context(self.teacher, self.renderer(images, z, v, gate)) for v in (w, other)]
        response = base.mask_context(contexts[0]-contexts[1], gate)
        encoded = self.bottleneck.encode(response-target)
        return torch.stack((F.mse_loss(response, target),
            encoded.square().mean()*self.bottleneck.response_scale,
            target.square().mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--dino', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--validation-steps', type=int, default=30)
    parser.add_argument('--check-gradients', action='store_true')
    parser.add_argument('--check-only', action='store_true', help='Check unequal contact counts without timing')
    args = parser.parse_args()
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if 12 % world:
        raise ValueError('Global batch 12 must be divisible by GPU count')
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(61)
    if world > 1:
        dist.init_process_group('nccl', device_id=torch.device('cuda', local_rank))
    saved = torch.load(args.bundle/'teacher.pt', map_location='cpu', mmap=True, weights_only=True)
    metadata = copy.deepcopy(saved['metadata'])
    metadata['teacher_config']['policy']['dino_model_name_or_path'] = str(args.dino)
    model = TeacherPolicy(metadata)
    model.load_state_dict(saved['ema_model'], strict=True)
    teacher = model.native.cuda().eval().requires_grad_(False)
    head = IndependentResponseMask().cuda().eval().requires_grad_(False)
    renderer = ResponseMaskedRenderer(FullpatchRenderer(teacher).cuda(), mask=head)
    student = torch.load(args.bundle/'renderer.pt', map_location='cpu', weights_only=True)
    assert student['architecture'] == 'fullpatch_independent_response'
    renderer.load_state_dict(student['state'], strict=True)
    bottleneck = base.ResponseBottleneck(**torch.load(args.bundle/'bottleneck.pt', weights_only=True)).cuda().eval()
    objective = Objective(teacher, renderer, bottleneck).train()
    parameters = [p for p in renderer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, fused=True)
    optimizer.load_state_dict(student['optimizer'])
    parallel = DDP(objective, device_ids=[local_rank], broadcast_buffers=False) if world > 1 else objective
    data = torch.load(args.bundle/'data.pt', weights_only=True, mmap=True)
    batches = {part: list(base.batches(data[part].numpy(), 12)) for part in ('train', 'val')}
    assert all(len(ids) == 12 for part in batches.values() for ids in part)

    def inputs(ids, donor, fp32=False):
        images, z, w, gate, alternates = base.inputs(data, ids, 3)
        return images, z.float() if fp32 else z, w, gate, alternates[donor]

    def sync():
        torch.cuda.synchronize()
        if world > 1:
            dist.barrier()

    def training_step(ids):
        values = inputs(ids[rank::world], student['epoch'] % 3)
        count = values[3].sum()
        total_count = count.clone()
        if world > 1:
            dist.all_reduce(total_count)
        with base.amp():
            loss, metrics = parallel(*values)
            weighted_loss = loss * (world*count/total_count)
        optimizer.zero_grad(set_to_none=True)
        weighted_loss.backward()
        nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        # Production logs synchronize each step too; include the same work.
        return metrics.detach().cpu().tolist()

    check = None
    if args.check_gradients or args.check_only:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
        ids = next((ids for ids in batches['train']
                    if len({int(data['gate'][ids[r::world]].sum()) for r in range(world)}) > 1),
                   batches['train'][0])
        values = inputs(ids[rank::world], student['epoch'] % 3, fp32=True)
        count = values[3].sum(); total_count = count.clone()
        if world > 1:
            dist.all_reduce(total_count)
        optimizer.zero_grad(set_to_none=True)
        loss, _ = parallel(*values)
        weighted = loss*(world*count/total_count)
        weighted.backward()
        ddp_loss = weighted.detach()/world
        if world > 1:
            dist.all_reduce(ddp_loss)
        ddp_grad = torch.cat([p.grad.flatten() for p in parameters]).detach().cpu()
        sync()
        if rank == 0:
            reference_renderer = copy.deepcopy(renderer)
            reference = Objective(teacher, reference_renderer, bottleneck).train()
            reference.zero_grad(set_to_none=True)
            serial_loss, _ = reference(*inputs(ids, student['epoch'] % 3, fp32=True))
            serial_loss.backward()
            serial_grad = torch.cat([p.grad.flatten() for p in reference_renderer.parameters() if p.requires_grad]).detach().cpu()
            distributed64, serial64 = ddp_grad.double(), serial_grad.double()
            relative = float((distributed64-serial64).norm()/serial64.norm())
            cosine = float(F.cosine_similarity(distributed64[None], serial64[None]))
            check = dict(precision='FP32 without TF32', distributed_loss=float(ddp_loss),
                         serial_loss=float(serial_loss.detach()), relative_gradient_l2=relative,
                         gradient_cosine=cosine, global_contact_slots=int(total_count),
                         contact_slots_by_rank=[int(data['gate'][ids[r::world]].sum()) for r in range(world)],
                         passed=relative < .003 and cosine > .9999)
            print('GRADIENT_CHECK', json.dumps(check), flush=True)
            (args.output.with_suffix('.gradient.json')).write_text(json.dumps(check, indent=2)+'\n')
            del reference, reference_renderer, serial_grad, serial_loss
            if not check['passed']:
                raise RuntimeError('Distributed objective differs from the single-GPU objective')
        sync()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.allow_tf32 = True
        if args.check_only:
            if rank == 0:
                args.output.write_text(json.dumps(check, indent=2)+'\n')
            if world > 1:
                dist.destroy_process_group()
            return

    for i in range(args.warmup):
        training_step(batches['train'][i % len(batches['train'])])
    sync()
    torch.cuda.reset_peak_memory_stats()
    training_seconds, validation_seconds = [], []
    for repeat in range(args.repeats):
        objective.train()
        sync(); started = time.perf_counter()
        for i in range(args.steps):
            training_step(batches['train'][i % len(batches['train'])])
        sync(); elapsed = time.perf_counter()-started
        training_seconds.append(elapsed/args.steps)
        objective.eval()
        sync(); started = time.perf_counter()
        totals = torch.zeros(4, device='cuda', dtype=torch.float64)
        for i in range(args.validation_steps):
            ids = batches['val'][i % len(batches['val'])][rank::world]
            values = inputs(ids, 0)
            with base.amp():
                metrics = objective.validation(*values)
            n = values[3].sum()
            totals[:3] += metrics.double()*n
            totals[3] += n
        if world > 1:
            dist.all_reduce(totals)
        sync(); elapsed = time.perf_counter()-started
        validation_seconds.append(elapsed/args.validation_steps)
        if rank == 0:
            print('TIMING', json.dumps(dict(repeat=repeat, train_step_seconds=training_seconds[-1],
                  validation_step_seconds=validation_seconds[-1], val_metrics=(totals[:3]/totals[3]).tolist())), flush=True)
    peaks = torch.tensor([torch.cuda.max_memory_allocated()/1024**3], device='cuda')
    if world > 1:
        dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
    if rank == 0:
        tr, va = statistics.median(training_seconds), statistics.median(validation_seconds)
        result = dict(world_size=world, gpu=torch.cuda.get_device_name(), global_batch=12,
            batch_per_gpu=12//world, torch_version=torch.__version__, teacher_step=saved['optimizer_step'],
            renderer_initial_epoch=student['epoch'], precision='bf16 autocast', gradient_check=check,
            sampled_training_windows=len(data['train']), sampled_validation_windows=len(data['val']),
            full_training_windows=data['full_train_count'], full_validation_windows=data['full_val_count'],
            steps_per_repeat=args.steps, repeats=args.repeats, warmup_steps=args.warmup,
            training_seconds_per_step=training_seconds, validation_seconds_per_step=validation_seconds,
            median_training_seconds_per_step=tr, median_validation_seconds_per_step=va,
            training_windows_per_second=12/tr, max_allocated_gib=float(peaks[0]),
            estimated_epoch_seconds=math.ceil(data['full_train_count']/12)*tr + math.ceil(data['full_val_count']/12)*va,
            caveat='Warm-cache sampled windows; epoch estimate excludes startup, checkpoint I/O and full-dataset cold reads',
            production_checkpoints_modified=False,
            code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        args.output.write_text(json.dumps(result, indent=2)+'\n')
        print('RESULT', json.dumps(result), flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
