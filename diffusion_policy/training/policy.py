"""Train the native teacher or rendered RGB policy with the matched 45/5 action protocol."""
import argparse
import copy
import json
import math
import time
from pathlib import Path
import torch
from torch import nn
from diffusers import DDIMScheduler
from .policy_models import make_policy, sample_action, save, export_teacher, checkpoint_metadata, clip_actions
from .data import load_features
from diffusion_policy.model.diffusion.ema_model import EMAModel
import signal

BATCH = 32
MAX_STEPS = 200000
VALIDATE_EVERY = 2000
PATIENCE = 20
VALIDATION_SEED = 52000


def feature_batch(features, indices):
    """Keep large caches in host memory and move only the requested windows."""
    if features.device.type == 'cpu':
        return features[indices.cpu()].cuda()
    return features[indices]


def is_improved(value, best):
    return value < best


@torch.inference_mode()
def validate(policy, features, metadata, wrench=None, batch_size=BATCH):
    policy.eval()
    scheduler = DDIMScheduler.from_config(metadata['scheduler_config'])
    scheduler.register_to_config(clip_sample=False)
    action_dim = int(metadata['action'].shape[-1])
    sums = torch.zeros(action_dim, device='cuda', dtype=torch.float64)
    normalized_sums = torch.zeros_like(sums)
    count = 0
    episodes = {}
    begin = metadata['action_start_index']
    end = begin + metadata['n_action_steps']
    for start in range(0, len(metadata['val']), batch_size):
        ids = metadata['val'][start:start+batch_size]
        generator = torch.Generator(device='cuda').manual_seed(VALIDATION_SEED+start)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            action = sample_action(policy, scheduler, feature_batch(features, metadata['windows'][ids]),
                                   generator, metadata['diffusion_inference_steps'],
                                   wrench[metadata['windows'][ids]] if wrench is not None else None)
        # Same physical OSC action clipping as the closed-loop policy server.
        action = clip_actions(action.float(), metadata)[:, begin:end]
        target = metadata['action'][ids, begin:end]
        valid = metadata['action_valid'][ids, begin:end]
        error = (action-target).square()
        sums += error[valid].double().sum(0)
        normalized_sums += (error*policy.action_scale.square())[valid].double().sum(0)
        count += int(valid.sum())
        for episode in torch.unique(metadata['episode'][ids]).tolist():
            mask = valid & (metadata['episode'][ids] == episode)[:, None]
            aggregate = episodes.setdefault(str(episode), [0., 0])
            aggregate[0] += error[mask].double().sum().item()
            aggregate[1] += int(mask.sum())*action_dim
    assert count > 0
    return dict(val_action_mse=float(sums.sum().item()/(count*action_dim)),
                val_normalized_action_mse=float(normalized_sums.sum().item()/(count*action_dim)),
                component_mse=(sums/count).tolist(), valid_action_timestamps=count,
                by_episode={key:value[0]/value[1] for key,value in episodes.items()})


def main(args):
    out=args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'complete.json').exists():return
    torch.set_num_threads(4);torch.set_float32_matmul_precision('high')
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    metadata = torch.load(args.data/'metadata.pt', map_location='cpu', weights_only=True)
    batch_size = getattr(args, 'batch_size', BATCH)
    validation_batch_size = getattr(args, 'validation_batch_size', None)
    if validation_batch_size is None:
        validation_batch_size = batch_size
    max_steps = getattr(args, 'max_steps', MAX_STEPS)
    validate_every = getattr(args, 'validate_every', VALIDATE_EVERY)
    patience = getattr(args, 'patience', PATIENCE)
    if min(batch_size, validation_batch_size, max_steps, validate_every, patience) < 1 or max_steps < validate_every:
        raise ValueError('Positive training settings and at least one validation are required')
    if getattr(args, 'dino', None) is not None:
        metadata['teacher_config']['policy']['dino_model_name_or_path'] = str(args.dino)
        metadata['teacher_config']['dino_model_path'] = str(args.dino)
    PROTOCOL = metadata['protocol_id']
    assert PROTOCOL in ('k4_teacher_student_holdout45_v1', 'teacher_student_holdout45_v1', 'hdf5_two_camera_response_v1')
    assert metadata['model_config']['n_cond_layers'] == 1
    assert metadata['training_episodes'] > 0 and metadata['validation_episodes'] > 0
    assert set(metadata['training_episode_ids']).isdisjoint(metadata['validation_episode_ids'])
    saved_metadata = checkpoint_metadata(metadata)
    encoder_config = args.data/'policy_encoder.json'
    encoder_name = None
    if args.method == 'civi-dp-dino' or (args.method == 'civi-dp' and encoder_config.is_file()):
        from .imagenet_features import load_rendered_features, DINO_VIT
        encoder_name = DINO_VIT if args.method == 'civi-dp-dino' else json.loads(encoder_config.read_text())['policy_visual_encoder']
        saved_metadata['policy_visual_encoder'] = encoder_name
        with torch.random.fork_rng(devices=[0]):
            features = load_rendered_features(args.data, metadata, encoder_name, dino=getattr(args, 'dino', None))
    elif PROTOCOL == 'hdf5_two_camera_response_v1' and args.method in ('teacher', 'dp-t', 'dp-force', 'dino-dp'):
        from .hdf5_data import raw_features
        from .imagenet_features import DINO_VIT
        from diffusion_policy.model.vision.imagenet_vit_patches import IMAGENET_VIT
        feature_kind = 'dino' if args.method in ('teacher', 'dino-dp') else ('imagenet-cls' if args.method == 'dp-force' else 'imagenet')
        with torch.random.fork_rng(devices=[0]):
            feature_path = raw_features(args.data, args.dino, feature_kind)
        features = torch.load(feature_path, mmap=True, weights_only=True)['z']
        if features.numel() * features.element_size() < 8 * 1024**3:
            features = features.cuda()
        if args.method != 'teacher':
            encoder_name = DINO_VIT if args.method == 'dino-dp' else IMAGENET_VIT
            saved_metadata['policy_visual_encoder'] = encoder_name
    else:
        features = load_features(args.data,args.method)
    wrench=torch.load(args.data/'auxiliary.pt',weights_only=True)['wrench'].cuda() if args.method in ('teacher', 'dp-force') else None
    if args.method == 'dp-force':
        wrench = wrench[..., :6]
    for key in ['windows', 'action', 'action_valid', 'episode', 'train', 'val']:
        metadata[key] = metadata[key].cuda()
    policy = make_policy(metadata,args.method).cuda()
    averaged = copy.deepcopy(policy).eval().requires_grad_(False)
    ema = EMAModel(averaged, power=.75)
    action_parameters = {id(p) for p in policy.model.parameters()}
    optimizer = torch.optim.AdamW([
        {'params': policy.model.parameters(), 'weight_decay': .001},
        {'params': [p for p in policy.parameters() if p.requires_grad and id(p) not in action_parameters], 'weight_decay': .000001},
    ], lr=.0001, betas=(.9,.95), fused=True)
    scheduler = DDIMScheduler.from_config(metadata['scheduler_config'])
    rng = torch.Generator(device='cuda').manual_seed(10042)
    protocol = dict(protocol_id=PROTOCOL, method=args.method, training_episodes=metadata['training_episodes'], validation_episodes=metadata['validation_episodes'],
        batch_size=batch_size, maximum_optimizer_steps=max_steps, seed=42, split_seed=metadata.get('split_seed',61),
        model_config=metadata['model_config'], phase_resampling=False,
        sampling='uniform training window indices with replacement; no phase weights',
        image_encoder='frozen DINOv3 patches; original two-layer image-query cross-attention and LSTM' if args.method=='teacher' else 'frozen DINOv3 patches of Fullpatch-rendered RGB', feature_storage='cuda',
        action_normalization='Gaussian fitted only on training episodes',
        validation_interval=validate_every, validation_batch_size=validation_batch_size, validation_seed=VALIDATION_SEED,
        validation_inference_steps=metadata['diffusion_inference_steps'],
        validation_scope='all held-out episodes and predicted action timestamps; padding excluded',
        validation_metric='physical action MSE with saved action_clip bounds',
        checkpoint_selection='minimum val_action_mse of EMA policy',
        early_stopping=dict(patience=patience, min_delta=0., mode='min'),
        optimizer='AdamW', learning_rate=.0001, betas=[.9,.95], warmup_steps=500,
        scheduler=f'cosine over maximum {max_steps} steps', ema_power=.75,task=metadata['task'],
        training_episode_ids=metadata['training_episode_ids'],validation_episode_ids=metadata['validation_episode_ids'],
        wrench_history_steps=20 if args.method in ('teacher', 'dp-force') else 0,
        force_encoder_layers=2 if args.method in ('teacher', 'dp-force') else 0,
        image_augmentation=False,contact_mask_curriculum=False)
    if encoder_name:
        source='rendered' if args.method in ('civi-dp', 'civi-dp-dino') else 'original'
        tokens='CLS' if args.method=='dp-force' else 'patch'
        protocol.update(policy_visual_encoder=encoder_name,
                        image_encoder=f'Frozen {encoder_name} {tokens} tokens of {source} RGB on all frames',
                        wrench_enters_action_policy=args.method=='dp-force')
    if 'observation_preprocessing' in metadata:
        protocol['observation_preprocessing'] = metadata['observation_preprocessing']
    if 'action_transform' in metadata:
        protocol['action_representation'] = metadata['action_representation']
        protocol['action_transform'] = metadata['action_transform']
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    step = 0;best = math.inf;best_step = 0;bad_checks = 0
    latest = out/'latest.pt'
    if latest.exists():
        state = torch.load(latest, map_location='cuda', weights_only=True)
        assert state['protocol']['protocol_id'] == PROTOCOL and state['protocol']['method']==args.method
        assert state['metadata'].get('policy_visual_encoder') == encoder_name
        policy.load_state_dict(state['model']);averaged.load_state_dict(state['ema_model'])
        optimizer.load_state_dict(state['optimizer']);ema.load_state_dict(state['ema'])
        rng.set_state(state['sampler_rng'].cpu());torch.cuda.set_rng_state(state['cuda_rng'].cpu())
        torch.set_rng_state(state['cpu_rng'].cpu())
        step=state['optimizer_step'];best=state['best_validation'];best_step=state['best_step'];bad_checks=state['bad_checks']
        resumed=dict(optimizer_step=step,best_step=best_step,best_val_action_mse=best,
                     bad_checks=bad_checks,patience=patience,
                     batch_size=batch_size, previous_batch_size=state['protocol']['batch_size'],
                     maximum_optimizer_steps=max_steps,
                     previous_maximum_optimizer_steps=state['protocol']['maximum_optimizer_steps'],
                     validation_batch_size=validation_batch_size,
                     restored_optimizer_learning_rate=optimizer.param_groups[0]['lr'],
                     previous_patience=state['protocol']['early_stopping']['patience'])
        (out/'status.json').write_text(json.dumps(dict(state='training',resumed=True,**resumed),indent=2)+'\n')
        print('TRAINING_RESUMED',json.dumps(resumed),flush=True)
        del state
    def checkpoint(full):
        state=dict(ema_model=averaged.state_dict(), optimizer_step=step, protocol=protocol,
                   metadata=saved_metadata, best_validation=best, best_step=best_step, bad_checks=bad_checks)
        if full:
            state.update(model=policy.state_dict(), optimizer=optimizer.state_dict(), ema=ema.state_dict(),
                         sampler_rng=rng.get_state(), cuda_rng=torch.cuda.get_rng_state(), cpu_rng=torch.get_rng_state())
        return state
    stopping=[False]
    signal.signal(signal.SIGTERM,lambda *_:stopping.__setitem__(0,True))
    started=time.monotonic();start_step=step;total=torch.zeros((),device='cuda');logged=0
    while step < max_steps and bad_checks < patience:
        policy.train()
        ids=metadata['train'][torch.randint(len(metadata['train']),(batch_size,),device='cuda',generator=rng)]
        target=metadata['action'][ids]*policy.action_scale+policy.action_offset
        noise=torch.randn(target.shape,device='cuda',generator=rng)
        timesteps=torch.randint(scheduler.config.num_train_timesteps,(batch_size,),device='cuda',generator=rng)
        noisy=scheduler.add_noise(target,noise,timesteps)
        step+=1
        factor=min(step/500,1.)*.5*(1+math.cos(math.pi*max(0,step-500)/max(1,max_steps-500)))
        for group in optimizer.param_groups:group['lr']=.0001*factor
        with torch.autocast('cuda',dtype=torch.bfloat16):
            prediction=policy(noisy,timesteps,feature_batch(features, metadata['windows'][ids]),
                              wrench[metadata['windows'][ids]] if wrench is not None else None)
            loss=(prediction.float()-noise).square().mean()
        optimizer.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
        optimizer.step();ema.step(policy);total+=loss.detach();logged+=1
        if step==1 or step%100==0:
            row=dict(optimizer_step=step,noise_mse=total.item()/logged,
                     batch_size=batch_size, learning_rate=optimizer.param_groups[0]['lr'],
                     steps_per_second=(step-start_step)/(time.monotonic()-started))
            with (out/'training.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            print('train',json.dumps(row),flush=True);total.zero_();logged=0
        if step%validate_every==0 or step==max_steps:
            with torch.random.fork_rng(devices=[0]):
                metrics=validate(averaged,features,metadata,wrench,validation_batch_size)
            value=metrics['val_action_mse']
            if not math.isfinite(value):raise FloatingPointError('Nonfinite validation MSE')
            improved=is_improved(value,best)
            if improved:best=value;best_step=step;bad_checks=0
            else:bad_checks+=1
            row=dict(optimizer_step=step,**metrics,improved=improved,
                     best_validation=best,best_step=best_step,bad_checks=bad_checks)
            if improved:
                save(out/'best.pt',checkpoint(False))
                if args.method=='teacher': export_teacher(out,averaged,metadata,step,protocol)
            save(latest,checkpoint(True))
            with (out/'validation.jsonl').open('a') as stream:stream.write(json.dumps(row)+'\n')
            (out/'status.json').write_text(json.dumps(dict(state='training',**row),indent=2)+'\n')
            print('validation',json.dumps(row),flush=True)
        if stopping[0]:
            save(latest,checkpoint(True));print('CHECKPOINTED_STOP',step,flush=True);return
    complete=dict(protocol_id=PROTOCOL,method=args.method,optimizer_step=step,best_step=best_step,
                  best_val_action_mse=best,bad_checks=bad_checks,patience=patience,checkpoint=str(out/'best.pt'),
                  stop_reason='patience' if bad_checks>=patience else 'maximum_steps')
    (out/'complete.json').write_text(json.dumps(complete,indent=2)+'\n')
    (out/'status.json').write_text(json.dumps(dict(state='training_complete',**complete),indent=2)+'\n')
    print('TRAINING_COMPLETE',json.dumps(complete),flush=True)
