"""Prepare portable HDF5 caches and the current teacher configuration."""
import json
from pathlib import Path
import numpy as np
import torch
from diffusion_policy.dataset.hdf5_dataset import HDF5TrajectoryDataset, read_hdf5_config
from .policy_models import save

PROTOCOL = 'hdf5_two_camera_response_v1'


def teacher_config(dataset, dino):
    contact = dataset.preprocessing['wrench']['contact']
    scheduler = dict(_target_='diffusers.schedulers.scheduling_ddim.DDIMScheduler',
        num_train_timesteps=100, beta_start=.0001, beta_end=.02, beta_schedule='squaredcos_cap_v2',
        clip_sample=False, set_alpha_to_one=True, steps_offset=0, prediction_type='epsilon')
    model = dict(n_emb=256, n_head=4, n_layer=8, n_cond_layers=1)
    policy = dict(_target_='diffusion_policy.policy.force_aware_diffusion_transformer_policy.ForceAwareDiffusionTransformerPolicy',
        shape_meta=dict(obs={**{k: dict(shape=[3, 224, 224], type='rgb') for k in dataset.camera_keys},
                            'wrench': dict(shape=[20, 6], type='low_dim')}, action=dict(shape=[dataset.action_dim])),
        noise_scheduler=scheduler, horizon=dataset.horizon, n_action_steps=dataset.n_action_steps,
        n_obs_steps=2, action_start_index=1, wrench_key='wrench', phase_wrench_key='wrench',
        future_phase_wrench_key=None, precontact_seconds=None, relative_pose_actions=False,
        action_representation=dataset.action_representation, num_inference_steps=8,
        dino_model_name_or_path=str(dino), dino_local_files_only=True, freeze_dino_backbone=True,
        wrench_history_steps=20, force_temporal_encoder='lstm', force_encoder_layers=2,
        pre_cross_self_attn_layers=0, cross_attn_query='image', cross_attn_layers=2,
        cross_attn_query_residual=True, camera_attention_mode='joint', **model,
        p_drop_emb=0., p_drop_attn=.1, causal_attn=False,
        free_threshold=contact['free_threshold'], contact_threshold=contact['contact_threshold'],
        contact_enter_frames=contact['enter_frames'], contact_exit_frames=contact['exit_frames'],
        contact_force_dims=[0, 1, 2], contact_history_reducer='last', contact_norm='l2',
        input_gate_enabled=False, preserve_zero_wrench=True, fusion_gate_mode='current_contact',
        image_blur_schedule=None, mask_schedule=None)
    return dict(policy=policy, dino_model_path=str(dino), observation_preprocessing=dataset.preprocessing)


def prepare(config_path, out, task, dino):
    config = read_hdf5_config(config_path)
    marker = out/'ready.json'
    if marker.exists():
        old = json.loads(marker.read_text())
        if old.get('hdf5_config') != config:
            raise ValueError('Existing cache has a different HDF5 configuration; use a new --data directory')
        return
    dataset = HDF5TrajectoryDataset(config, 'all')
    normalizer = dataset.get_normalizer()
    cfg = teacher_config(dataset, dino)
    windows, actions, valid, episodes, contact = [], [], [], [], []
    for ep_id, current in dataset.samples:
        rows, mask = dataset.sample_indices(ep_id, current)
        ep = dataset.episodes[ep_id]
        windows.append(dataset.frame_offsets[ep_id] + rows[:2])
        actions.append(ep['actions'][rows]); valid.append(mask); episodes.append(ep_id)
        contact.append(ep['phase'][rows] == 2)
    episode = torch.tensor(episodes)
    train = torch.where(torch.isin(episode, torch.tensor(dataset.training_episode_ids)))[0]
    val = torch.where(torch.isin(episode, torch.tensor(dataset.validation_episode_ids)))[0]
    n_frames = int(dataset.frame_offsets[-1])
    stream_config = dataset.preprocessing['wrench']
    filter_config = dict(stream_config['filter'], source_key=stream_config['source_key'],
                         timestamp_key=stream_config.get('timestamp_key'), timestamp_unit=stream_config['timestamp_unit'])
    metadata = dict(protocol_id=PROTOCOL, task=task, model_config={k: cfg['policy'][k] for k in ('n_emb','n_head','n_layer','n_cond_layers')},
        horizon=dataset.horizon, action_start_index=1, n_action_steps=dataset.n_action_steps,
        action_dim=dataset.action_dim, action_representation=dataset.action_representation, action_clip=dataset.action_clip,
        scheduler_config={k: v for k,v in cfg['policy']['noise_scheduler'].items() if k != '_target_'},
        diffusion_inference_steps=8, frame_indices=torch.arange(n_frames),
        windows=torch.from_numpy(np.stack(windows)), action=torch.from_numpy(np.stack(actions)),
        action_valid=torch.from_numpy(np.stack(valid)), action_contact=torch.from_numpy(np.stack(contact)),
        episode=episode, train=train, val=val, teacher_config=cfg,
        normalizer_state=normalizer.state_dict(), observation_preprocessing=dataset.preprocessing,
        training_episodes=len(dataset.training_episode_ids), validation_episodes=len(dataset.validation_episode_ids),
        training_episode_ids=dataset.training_episode_ids, validation_episode_ids=dataset.validation_episode_ids,
        split_seed=config.get('split_seed',61),
        action_scale=normalizer['action'].params_dict['scale'].detach().clone(),
        action_offset=normalizer['action'].params_dict['offset'].detach().clone(),
        wrench_scale=normalizer['wrench'].params_dict['scale'].detach().clone(),
        wrench_offset=normalizer['wrench'].params_dict['offset'].detach().clone(),
        wrench_history_steps=20, force_encoder_layers=2, force_encoder_dropout=.1,
        wrench_filter=filter_config, wrench_window=dict(steps=20, start_offset=-19, stride=1, pad_mode='zero'))
    out.mkdir(parents=True, exist_ok=True)
    save(out/'metadata.pt',metadata)
    auxiliary=[]
    for ep in dataset.episodes:
        labels=np.broadcast_to(ep['phase'][:,None,None],(*ep['wrench'].shape[:2],1))
        auxiliary.append(np.concatenate([ep['wrench'],labels],axis=-1).astype(np.float32))
    save(out/'auxiliary.pt',dict(wrench=torch.from_numpy(np.concatenate(auxiliary))))
    rgb=torch.empty(n_frames,2,3,224,224,dtype=torch.uint8)
    for ep_id,ep in enumerate(dataset.episodes):
        for t in range(len(ep['actions'])):
            rgb[dataset.frame_offsets[ep_id]+t]=dataset.frame_rgb(ep_id,t)
    save(out/'raw_rgb.pt',dict(rgb=rgb,frame_indices=metadata['frame_indices']))
    report=dict(task=task,protocol_id=PROTOCOL,hdf5_config=config,raw_rgb_source=str((out/'raw_rgb.pt').resolve()),
        observation_preprocessing=dataset.preprocessing,training_episode_ids=dataset.training_episode_ids,
        validation_episode_ids=dataset.validation_episode_ids,
        episodes=[dict(index=i,path=ep['path'],group=ep['group'],frames=len(ep['actions'])) for i,ep in enumerate(dataset.episodes)])
    marker.write_text(json.dumps(report,indent=2)+'\n')
    print('HDF5_READY',len(dataset.episodes),'episodes',n_frames,'frames',dataset.camera_keys,flush=True)


@torch.no_grad()
def raw_features(directory, dino, kind, device='cuda'):
    from diffusion_policy.model.vision.imagenet_vit_patches import ImageNetViTPatches, IMAGENET_VIT
    if kind not in ('dino', 'imagenet', 'imagenet-cls'):
        raise ValueError(f'Unknown frozen encoder feature kind: {kind}')
    path=directory/{'dino':'raw_features.pt', 'imagenet':'imagenet_raw_features.pt',
                    'imagenet-cls':'imagenet_raw_cls.pt'}[kind]
    if path.exists():
        return path
    rgb=torch.load(directory/'raw_rgb.pt',mmap=True,weights_only=True)['rgb']
    if kind=='dino':
        from transformers import AutoModel
        encoder=AutoModel.from_pretrained(str(dino),local_files_only=True).to(device).eval().requires_grad_(False)
        mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
        start=1+int(getattr(encoder.config,'num_register_tokens',0))
        encode=lambda image: encoder(pixel_values=(image-mean)/std).last_hidden_state[:,start:]
        name='DINOv3 ViT-B/16'
    else:
        encoder=ImageNetViTPatches().to(device).eval()
        encode=encoder;name=IMAGENET_VIT
    # The ImageNet patch and CLS baselines share one frozen encoder pass.
    targets = {path: 196} if kind=='dino' else {
        directory/'imagenet_raw_features.pt':196, directory/'imagenet_raw_cls.pt':1}
    outputs = {target:torch.empty(len(rgb),2,count,768,dtype=torch.float16)
               for target,count in targets.items() if not target.exists()}
    for begin in range(0,len(rgb),24):
        images=rgb[begin:begin+24].flatten(0,1).to(device).float()/255
        with torch.autocast(torch.device(device).type,dtype=torch.bfloat16,enabled=torch.device(device).type=='cuda'):
            if kind=='dino':
                encoded = {path:encode(images)}
            else:
                cls,patches=encoder.cls_and_patches(images)
                encoded={directory/'imagenet_raw_features.pt':patches, directory/'imagenet_raw_cls.pt':cls}
        for target,features in outputs.items():
            tokens=encoded[target];count=targets[target]
            if tokens.shape[1:] != (count,768):
                raise ValueError(f'Expected {count} ViT-B/16 tokens of width 768')
            features[begin:begin+24]=tokens.reshape(-1,2,count,768).half().cpu()
        if begin % 2400 == 0:
            print('RAW_FEATURES',kind,begin+len(images)//2,'/',len(rgb),flush=True)
    for target,features in outputs.items():
        save(target,dict(z=features,policy_visual_encoder=name))
    return path
