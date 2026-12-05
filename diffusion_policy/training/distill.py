"""Train the fullpatch renderer under the frozen independent response mask."""
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from diffusion_policy.model.vision.response_renderer import FullpatchRenderer, RGB_CLIP_ONLY
from diffusion_policy.model.vision.independent_response_mask import ResponseMaskedRenderer
from . import response as base
from .early_stopping import StudentEarlyStopping


@torch.no_grad()
def validation(teacher, model, data, bottleneck, batch):
    totals = np.zeros(4)
    model.eval()
    for rows in base.batches(data['val'].numpy(), batch):
        images, z, w, gate, alt = base.inputs(data, rows, 1)
        with base.amp():
            target = base.mask_context(base.targets(teacher, z, w, gate) - base.targets(teacher, z, alt[0], gate), gate)
            contexts = [base.context(teacher, model(images, z, v, gate)) for v in (w, alt[0])]
            response = base.mask_context(contexts[0] - contexts[1], gate)
            projected_mse = 0.
            if bottleneck is not None:
                encoded = bottleneck.encode(response - target)
                projected_mse = encoded.square().mean().item()*bottleneck.response_scale.item()
        n = int(gate.sum())
        totals += [F.mse_loss(response, target).item()*n,
                   projected_mse*n,
                   target.square().mean().item()*n, n]
    result = dict(context_response_mse=float(totals[0]/totals[3]),
                  zero_response_mse=float(totals[2]/totals[3]))
    if bottleneck is not None:
        result['latent_response_mse'] = float(totals[1]/totals[3])
    return result


def distill(args, teacher, data, bottleneck, *, response_mask=None, rgb_clip_only=False):
    directory = args.out / 'renderer'
    directory.mkdir(exist_ok=True)
    best = directory / 'best.pt'
    selection_path = directory / 'selection.json'
    if rgb_clip_only and (response_mask is not None or bottleneck is not None):
        raise ValueError('RGB-clip-only distillation uses full context without a mask')
    monitor = 'context_response_mse' if rgb_clip_only else 'latent_response_mse'
    stopping_config = dict(max_epochs=args.epochs, patience=args.patience,
                           min_delta=args.min_delta, min_epochs=args.min_epochs,
                           monitor=monitor, mode='min', validation_every_epochs=1)
    if selection_path.exists():
        selection = json.loads(selection_path.read_text())
        if selection['early_stopping'] != stopping_config or not best.exists():
            raise ValueError('Completed student selection does not match this run')
        return best
    torch.manual_seed(args.seed)
    model = FullpatchRenderer(teacher, bounded_residual=not rgb_clip_only).cuda()
    architecture = RGB_CLIP_ONLY if rgb_clip_only else 'fullpatch'
    if response_mask is not None:
        from diffusion_policy.model.vision.independent_response_mask import ResponseMaskedRenderer
        architecture = 'fullpatch_independent_response'
        model = ResponseMaskedRenderer(model, mask=response_mask.requires_grad_(False).eval())
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-4, fused=True)
    history, start = [], 0
    stopping = StudentEarlyStopping(args.patience, args.min_delta, args.min_epochs)
    latest = directory / 'latest.pt'
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if saved.get('early_stopping') != stopping_config or saved['architecture'] != architecture:
            raise ValueError('Use a new output directory for early-stopped distillation')
        model.load_state_dict(saved['state'])
        optimizer.load_state_dict(saved['optimizer'])
        start, history = saved['epoch'], saved['history']
        torch.set_rng_state(saved['cpu_rng'])
        torch.cuda.set_rng_state(saved['cuda_rng'])
        stopping = StudentEarlyStopping(**saved['stopping_state'])
        del saved
    epoch = start
    for epoch in range(start+1, args.epochs+1):
        if stopping.should_stop(epoch-1):
            epoch -= 1
            break
        model.train()
        if response_mask is not None:
            response_mask.eval()
        totals = np.zeros(5)
        batches = base.batches(data['train'].numpy(), args.batch, args.seed+epoch-1)
        for step, rows in enumerate(batches, 1):
            images, z, w, gate, alternates = base.inputs(data, rows, 3)
            other = alternates[(epoch-1) % 3]
            with torch.no_grad(), base.amp():
                target = base.mask_context(base.targets(teacher, z, w, gate), gate)
                delta = target - base.mask_context(base.targets(teacher, z, other, gate), gate)
            with base.amp():
                real, wrong = model(images, z, w, gate), model(images, z, other, gate)
                c = base.mask_context(base.context(teacher, real, grad=True), gate)
                other_c = base.mask_context(base.context(teacher, wrong, grad=True), gate)
                response_error = c-other_c-delta
                if rgb_clip_only:
                    response_loss = response_error.square().mean()
                else:
                    response_loss = bottleneck.encode(response_error).square().mean()*bottleneck.response_scale
                absolute = F.mse_loss(c, target)
                pixel = F.mse_loss(real[gate], images[gate])
                loss = response_loss + .1*absolute
                if not rgb_clip_only:
                    loss = loss + pixel
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            n = int(gate.sum())
            totals += n*np.array([loss.item(), response_loss.item(), absolute.item(), pixel.item(), 1])
            if rgb_clip_only and (step == 1 or step % 200 == 0):
                print(f'epoch={epoch} batch={step} loss={loss.item():.6f}', flush=True)
        entry = dict(epoch=epoch, loss=float(totals[0]/totals[-1]),
                     absolute_context_mse=float(totals[2]/totals[-1]), pixel_mse=float(totals[3]/totals[-1]))
        entry[monitor] = float(totals[1]/totals[-1])
        state = {k:v.detach().cpu() for k,v in model.state_dict().items()}
        entry['validation'] = validation(teacher, model, data, bottleneck, args.batch)
        improved = stopping.update(entry['validation'][monitor], epoch)
        checkpoint = dict(state=state, architecture=architecture, epoch=epoch, seed=args.seed,
                          teacher=str(args.teacher.resolve()), rgb_limit=None if rgb_clip_only else base.LIMIT,
                          validation=entry['validation'], early_stopping=stopping_config,
                          metadata=getattr(args, 'checkpoint_metadata', {}))
        if improved:
            base.save(best, checkpoint)
        if epoch in (2, 6, 12, 24, 40, args.epochs):
            base.save(directory/f'epoch{epoch:02d}.pt', checkpoint)
        entry.update(best_epoch=stopping.best_epoch, best_validation=stopping.best_value,
                     bad_epochs=stopping.bad_epochs)
        history.append(entry)
        base.report(directory/'training.json', history)
        base.save(latest, dict(**checkpoint, optimizer=optimizer.state_dict(), history=history,
                              cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                              stopping_state=stopping.state_dict()))
        print('fullpatch', json.dumps(entry), 'elapsed', base.clock(), flush=True)
        if stopping.should_stop(epoch):
            break
    selection = dict(early_stopping=stopping_config, trained_epochs=epoch,
                     selected_epoch=stopping.best_epoch, selected_validation=stopping.best_value,
                     stop_reason='patience' if stopping.should_stop(epoch) else 'max_epochs',
                     selected_checkpoint=str(best.resolve()))
    base.report(selection_path, selection)
    print('Student selection', json.dumps(selection), flush=True)
    return best
