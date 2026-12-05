"""Prepare current-frame RGB and same-partition wrench-response data."""
import json
from pathlib import Path
import numpy as np
import torch
from . import response as base
from .policy_models import save
from diffusion_policy.model.vision.response_renderer import load_model


def prepare_cache(teacher, metadata, directory, source_data, teacher_path, raw_rgb=None):
    reference = directory/'data_reference.json'
    if reference.exists():
        paths = json.loads(reference.read_text())
        data = torch.load(directory/'data_small.pt', weights_only=True, mmap=True)
        data['rgb'] = torch.load(paths['rgb'], weights_only=True, mmap=True)['rgb']
        data['z'] = torch.load(paths['z'], weights_only=True, mmap=True)['z']
        return data
    if (directory/'data.pt').exists():
        return torch.load(directory/'data.pt', weights_only=True, mmap=True)
    info = json.loads((source_data/'ready.json').read_text())
    source = torch.load(raw_rgb or info['raw_rgb_source'], mmap=True, weights_only=True)
    z = torch.load(source_data/'raw_features.pt', mmap=True, weights_only=True)['z']
    aux = torch.load(source_data/'auxiliary.pt', weights_only=True)['wrench']
    windows = metadata['windows']; phase = aux[windows, -1, 6] == 2
    normalized = []
    for raw in aux[windows, :, :6].split(256):
        wrench, _, _ = base.WrenchPreprocessor.from_policy(teacher)({'wrench':raw.cuda()})
        normalized.append(wrench.cpu())
    donors = np.full((len(windows),3), -1, np.int64)
    rng = np.random.default_rng(61); contacts=[]
    gate = phase.numpy(); episodes = metadata['episode'].numpy()
    for partition in [metadata['train'].numpy(), metadata['val'].numpy()]:
        rows = partition[gate[partition,-1]]; contacts.append(torch.from_numpy(rows))
        # Draw from the matching contact pattern, then reject the same episode.
        # Avoid scanning every candidate for every row on large datasets.
        if len(rows) < 20000:
            for row in rows:
                eligible = rows[(episodes[rows] != episodes[row]) & (gate[rows] == gate[row]).all(1)]
                assert len(eligible), 'No within-partition cross-episode wrench donor'
                donors[row] = rng.choice(eligible, 3, replace=len(eligible)<3)
        else:
            patterns = gate[rows, 0].astype(np.int8) * 2 + gate[rows, 1].astype(np.int8)
            for pattern in np.unique(patterns):
                selected = rows[patterns == pattern]
                by_episode = {ep: selected[episodes[selected] == ep] for ep in np.unique(episodes[selected])}
                assert len(by_episode) >= 2, 'No within-partition cross-episode wrench donor'
                for ep, ep_rows in by_episode.items():
                    eligible = selected[episodes[selected] != ep]
                    donors[ep_rows] = rng.choice(eligible, (len(ep_rows), 3), replace=True)
        assert (donors[rows]>=0).all()
        assert np.isin(donors[rows], partition).all()
    begin=metadata['action_start_index']; end=begin+metadata['n_action_steps']
    data=dict(rgb=source['rgb'], z=z, windows=windows, wrench=torch.cat(normalized), gate=phase,
        action=metadata['action'][:,begin:end], action_keep=metadata['action_contact'][:,begin:end],
        ep=metadata['episode'], donors=torch.from_numpy(donors), train=contacts[0], val=contacts[1],
        train_frames=windows[metadata['train']].unique(), val_frames=windows[metadata['val']].unique())
    assert not set(data['train_frames'].tolist()) & set(data['val_frames'].tolist())
    if z.numel() * z.element_size() >= 8 * 1024**3:
        small = {k: v for k, v in data.items() if k not in ('rgb', 'z')}
        save(directory/'data_small.pt', small)
        (directory/'data_reference.json').write_text(json.dumps(dict(
            rgb=str(Path(raw_rgb or info['raw_rgb_source']).resolve()),
            z=str((source_data/'raw_features.pt').resolve())), indent=2)+'\n')
    else:
        save(directory/'data.pt', data)
    (directory/'data.json').write_text(json.dumps(dict(protocol_id=metadata['protocol_id'],
        teacher=str(teacher_path), training_episode_ids=metadata['training_episode_ids'],
        validation_episode_ids=metadata['validation_episode_ids'], fit_contact_windows=len(contacts[0]),
        validation_contact_windows=len(contacts[1]), donor_partition='strictly within train or validation'),indent=2)+'\n')
    return data


def load_features(directory, method):
    if method != 'teacher':
        raise ValueError('The current student requires its frozen ImageNet encoder marker')
    return torch.load(directory/'raw_features.pt', mmap=True, weights_only=True)['z'].cuda()


@torch.no_grad()
def render_current(model, image, native, wrench, contact):
    # Render each frame once as the current observation. Reuse that exact RGB
    # whenever the frame later appears as a past observation in a DP window.
    images = image[:, None].expand(-1, 2, -1, -1, -1, -1)
    patches = native[:, None].expand(-1, 2, -1, -1, -1)
    histories = wrench[:, None].expand(-1, 2, -1, -1)
    gate = torch.zeros((len(image), 2), dtype=torch.bool, device=image.device)
    gate[:, 1] = contact
    return model(images, patches, histories, gate)[:, 1]

@torch.no_grad()
def prepare_dp_data(teacher, metadata, data, out, checkpoint):
    from types import SimpleNamespace
    args = SimpleNamespace(name="fullpatch", checkpoint=checkpoint)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('high')
    out.mkdir(exist_ok=True, parents=True)
    assert torch.equal(metadata['windows'], data['windows'])
    save(out/'metadata.pt', metadata)
    model = load_model(teacher, args.checkpoint)
    frames = data['windows'].flatten()
    needed = frames.unique().numpy()
    histories = torch.zeros((len(data['rgb']), 20, 6))
    contact = torch.zeros(len(data['rgb']), dtype=torch.bool)
    histories[frames] = data['wrench'].flatten(0, 1)
    contact[frames] = data['gate'].flatten()
    rgb = data['rgb'].clone()
    changed_sum = 0.
    for ids in base.batches(needed, 24):
        image = data['rgb'][ids].cuda().float().div_(255)
        native = data['z'][ids].cuda()
        gate = contact[ids].cuda()
        with base.amp():
            rendered = render_current(model, image, native, histories[ids].cuda(), gate)
            pixels = rendered.mul(255).round().byte()
            assert torch.equal(pixels[~gate], data['rgb'][ids][~gate.cpu()].cuda())
        rgb[ids] = pixels.cpu()
        changed_sum += (rendered[gate] - image[gate]).abs().sum().item()
    save(out / f'{args.name}_rgb.pt', dict(rgb=rgb, contact=contact, frame_indices=metadata['frame_indices']))
    base.report(out/'fullpatch.json', dict(renderer=str(checkpoint.resolve()),
        rendered_observation_frames=len(needed), contact_frames=int(contact.sum()),
        contact_rgb_mae=changed_sum/(int(contact.sum())*2*3*224*224),
        closed_gate_identity_checked=True, representation='uint8 RGB',
        rendering='current frame canonical slot, same function offline and online'))
