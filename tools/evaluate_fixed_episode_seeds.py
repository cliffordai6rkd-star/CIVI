"""Replay one held-out episode's identical CIVI features with independent policy seeds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from diffusers import DDIMScheduler

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from diffusion_policy.training.policy_models import BaselinePolicy, sample_action


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(values):
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                p95=float(np.quantile(values, .95)), maximum=float(np.max(values)))


def plot(out, actions, target, contact, seeds, episode):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ('dx', 'dy', 'dz', 'dRx', 'dRy', 'dRz', 'gripper')
    fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharex=True, layout='constrained')
    times = np.arange(actions.shape[1]) / 20
    for component, ax in enumerate(axes.flat[:7]):
        ax.fill_between(times, -1, 1, where=contact, color='#fae5c6', alpha=.65)
        for values in actions:
            ax.plot(times, values[:, component], color='#74829b', alpha=.35, linewidth=.7)
        ax.plot(times, actions.mean(0)[:, component], color='#3656c6', linewidth=1.4, label='Seed mean')
        ax.plot(times, target[:, component], color='#222222', linestyle='--', linewidth=1, label='Demonstration')
        ax.set_title(labels[component], loc='left')
        ax.set_ylim(-1.05, 1.05)
        ax.grid(alpha=.2)
        ax.set_ylabel('Controller input [-1, 1]')
    axes.flat[0].legend(fontsize=8, loc='lower right')
    axes.flat[7].axis('off')
    axes.flat[7].text(.03, .8,
        'Identical recorded observations for every seed\n'
        'Gray: individual sampled actions\nBlue: seed mean; dashed black: demonstration\n'
        'Orange background: contact gate active\n'
        f'Seeds: {seeds[0]} through {seeds[-1]}\n'
        'DDIM 8 steps; execute first predicted action\n'
        'Offline replay: no policy-dependent environment changes',
        transform=axes.flat[7].transAxes, fontsize=10, va='top', linespacing=1.7)
    for ax in axes[-1]:
        ax.set_xlabel('Time in recorded episode (s)')
    fig.suptitle(f'K4 CIVI-DP / held-out episode {episode} / {len(seeds)} policy seeds', fontsize=15)
    fig.savefig(out/'action_traces.png', dpi=160)
    fig.savefig(out/'action_traces.pdf')
    plt.close(fig)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=int, default=17)
    parser.add_argument('--seed-count', type=int, default=10)
    parser.add_argument('--start-seed', type=int, default=130000)
    args = parser.parse_args()
    if args.seed_count < 2:
        parser.error('--seed-count must be at least 2')
    task = REPO/'libero_ft_model/k4_close_bottom_open_top'
    run = task/'student_full_patch/runs/20261130_holdout45_independent_mask_v1'
    out = task/f'civi_data/seed_sensitivity_episode{args.episode}'
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    metadata = torch.load(run/'dp_data/metadata.pt', weights_only=True)
    assert args.episode in metadata['validation_episode_ids']
    rows = (metadata['episode'] == args.episode).nonzero().flatten()
    assert torch.isin(rows, metadata['val']).all()
    windows = metadata['windows'][rows]
    frames = windows.unique(sorted=True)
    cached = torch.load(run/'dp_data/imagenet_vit_b16_features.pt', mmap=True, weights_only=True)
    state = torch.load(run/'dp/best.pt', weights_only=True, map_location='cpu')
    assert cached['source']['encoder'] == state['metadata']['policy_visual_encoder']
    assert cached['source']['renderer_sha256'] == digest(run/'renderer/best.pt')
    features = cached['z'][frames].cuda()
    local_windows = torch.searchsorted(frames, windows).cuda()
    policy = BaselinePolicy(state['metadata'], 'dp-t').cuda().eval().requires_grad_(False)
    policy.load_state_dict(state['ema_model'], strict=True)
    scheduler = DDIMScheduler.from_config(state['metadata']['scheduler_config'])
    scheduler.register_to_config(clip_sample=False)
    start = metadata['action_start_index']
    steps = metadata['n_action_steps']
    target_chunk = metadata['action'][rows, start:start+steps].numpy()
    valid_chunk = metadata['action_valid'][rows, start:start+steps].numpy()
    target = target_chunk[:, 0]
    valid = valid_chunk[:, 0]
    rgb = torch.load(run/'dp_data/fullpatch_rgb.pt', weights_only=True, mmap=True)
    contact = rgb['contact'][windows[:, -1]].numpy()
    seeds = list(range(args.start_seed, args.start_seed + args.seed_count))
    records, chunks = [], []
    began = time.monotonic()

    def replay(seed):
        generator = torch.Generator(device='cuda').manual_seed(seed)
        predictions = []
        for window in local_windows:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = sample_action(policy, scheduler, features[window][None], generator,
                                           metadata['diffusion_inference_steps'])
            predictions.append(prediction[0, start:start+steps].float().clamp(-1, 1).cpu())
        return torch.stack(predictions).numpy()

    for seed in seeds:
        chunk = replay(seed)
        action = chunk[:, 0]
        error = (action-target)**2
        row = dict(seed=seed, executed_action_mse=float(error[valid].mean()),
                   translation_mse=float(error[valid, :3].mean()),
                   rotation_mse=float(error[valid, 3:6].mean()),
                   gripper_mse=float(error[valid, 6].mean()),
                   eight_step_action_mse=float(((chunk-target_chunk)**2)[valid_chunk].mean()))
        chunks.append(chunk)
        records.append(row)
        print('SEED_RESULT', json.dumps(row), 'elapsed_s', round(time.monotonic()-began, 1), flush=True)
    chunks = np.stack(chunks)
    actions = chunks[:, :, 0]
    # Re-run the entire sequence after other seeds and unrelated global RNG use.
    torch.randn(31, device='cuda')
    repeat = replay(seeds[0])
    repeat_difference = float(np.max(np.abs(repeat-chunks[0])))
    std = actions.std(0)
    ranges = actions.max(0)-actions.min(0)
    low, high = np.triu_indices(len(seeds), k=1)
    difference = actions[low]-actions[high]
    gripper_positive = actions[:, :, 6] > 0
    gripper_mixed = gripper_positive.any(0) & ~gripper_positive.all(0)
    report = dict(
        task='k4_close_bottom_open_top', episode=args.episode, windows=len(rows),
        seeds=seeds, checkpoint=str(run/'dp/best.pt'), checkpoint_sha256=digest(run/'dp/best.pt'),
        selected_optimizer_step=state['optimizer_step'], encoder=state['metadata']['policy_visual_encoder'],
        inference_steps=metadata['diffusion_inference_steps'], contact_windows=int(contact.sum()),
        scope='Fixed held-out demonstration observations and selected-renderer ImageNet patch cache. '
              'Production sample_action, batch 1, one independent advancing CUDA RNG per episode seed. '
              'All seeds read identical features; no closed-loop simulation or success-rate measurement.',
        action_units='Seven clipped OSC controller inputs in [-1,1]; not metres or radians',
        same_seed_repeated_full_episode_max_difference=repeat_difference,
        per_seed=records,
        component_mean_seed_std=std.mean(0).tolist(),
        component_p95_seed_range=np.quantile(ranges, .95, axis=0).tolist(),
        component_max_seed_range=ranges.max(0).tolist(),
        pairwise_translation_l2=summarize(np.linalg.norm(difference[:, :, :3], axis=-1)),
        pairwise_rotation_l2=summarize(np.linalg.norm(difference[:, :, 3:6], axis=-1)),
        gripper_sign_disagreement_windows=int(gripper_mixed.sum()),
        gripper_sign_disagreement_contact_windows=int(gripper_mixed[contact].sum()),
        gripper_disagreement_example_windows=np.flatnonzero(gripper_mixed)[:20].tolist(),
        elapsed_seconds=time.monotonic()-began,
    )
    for name, mask in [('contact', contact), ('free', ~contact)]:
        if mask.any():
            report[name] = dict(windows=int(mask.sum()),
                               component_mean_seed_std=std[mask].mean(0).tolist(),
                               pairwise_translation_l2=summarize(np.linalg.norm(difference[:, mask, :3], axis=-1)),
                               gripper_sign_disagreement_windows=int(gripper_mixed[mask].sum()))
    np.savez_compressed(out/'actions.npz', actions=actions, predicted_chunks=chunks, reference=target,
                        reference_chunks=target_chunk, valid=valid, contact=contact, seeds=seeds,
                        current_frame_indices=metadata['frame_indices'][windows[:, -1]].numpy())
    with (out/'per_seed.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    (out/'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    plot(out, actions, target, contact, seeds, args.episode)
    print('COMPLETE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
