"""OpenPI pi0/civi-pi0 LoRA; fixed 20000 updates with heldout loss logging."""
import argparse
import dataclasses
import functools
import hashlib
import h5py
import json
import logging
import math
import os
from pathlib import Path
import sys
import time

REPO = Path('/home/djhpc/dp_training/dp_hirol_main/ForceVLA')
RUN = Path(__file__).resolve().parent
sys.path[:0] = [str(REPO / 'src'), str(REPO / 'scripts')]

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
from openpi import transforms
from openpi.models import pi0
from openpi.policies import libero_policy
from openpi.shared.normalize import NormStats
from openpi.training import checkpoints, config, data_loader, optimizer, sharding, weight_loaders
import train as upstream


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


class Dataset:
    def __init__(self, split):
        self.protocol = json.loads((RUN / 'protocol.json').read_text())
        self.ids = self.protocol['training_episode_ids' if split == 'train' else 'validation_episode_ids']
        self.paths = [RUN.parent / 'hdf5' / f'episode_{ep:06d}.h5' for ep in self.ids]
        self.states, self.actions = [], []
        for path in self.paths:
            with h5py.File(path, 'r') as f:
                assert f.attrs['complete'] == 1
                self.states.append(f['state'][:])
                self.actions.append(f['actions'][:])
        self.offsets = np.cumsum([0] + [len(x) for x in self.actions])
        rendered_path = os.environ.get('CIVI_RENDERED_RGB')
        self.rendered = None
        if rendered_path:
            self.rendered = torch.load(rendered_path, map_location='cpu', weights_only=True, mmap=True)['rgb']
            self.global_offsets = [0]
            for ep in range(200):
                with h5py.File(RUN.parent/'hdf5'/f'episode_{ep:06d}.h5', 'r') as f:
                    self.global_offsets.append(self.global_offsets[-1] + len(f['actions']))
            assert tuple(self.rendered.shape) == (self.global_offsets[-1], 2, 3, 224, 224)
        self.rows = np.arange(self.offsets[-1], dtype=np.int64)
        if split == 'val' and len(self.rows) > 512:
            self.rows = np.linspace(0, len(self.rows)-1, 512, dtype=np.int64)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        ep = int(np.searchsorted(self.offsets, row, side='right') - 1)
        t = int(row - self.offsets[ep])
        future = np.minimum(t + np.arange(50), len(self.actions[ep])-1)
        if self.rendered is None:
            with h5py.File(self.paths[ep], 'r') as f:
                image, wrist = f['image'][t], f['wrist_image'][t]
        else:
            frame = self.global_offsets[self.ids[ep]] + t
            image = self.rendered[frame, 0].permute(1, 2, 0).numpy()
            wrist = self.rendered[frame, 1].permute(1, 2, 0).numpy()
        return {'observation/state': self.states[ep][t], 'observation/image': image,
                'observation/wrist_image': wrist, 'actions': self.actions[ep][future],
                'prompt': self.protocol['prompt']}


class PaddedValidation:
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.size = math.ceil(len(dataset) / batch_size) * batch_size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return self.dataset[min(index, len(self.dataset) - 1)]


@dataclasses.dataclass(frozen=True)
class CiviData(config.DataConfigFactory):
    def create(self, assets_dirs, model_config):
        values = json.loads((RUN / 'data/norm.json').read_text())
        norm = {key: NormStats(mean=np.array(value['mean'], np.float32), std=np.array(value['std'], np.float32))
                for key, value in values.items()}
        return config.DataConfig(
            repo_id='forcebench_weight_sort', asset_id='forcebench_weight_sort', norm_stats=norm,
            data_transforms=transforms.Group(inputs=[libero_policy.LiberoInputs(model_config.action_dim)],
                                             outputs=[libero_policy.LiberoOutputs()]),
            model_transforms=config.ModelTransformFactory()(model_config), use_quantile_norm=False,
        )


def make_config():
    model = pi0.Pi0Config(paligemma_variant='gemma_2b_lora', action_expert_variant='gemma_300m_lora')
    return config.TrainConfig(
        name='forcebench_weight_sort', exp_name=RUN.name, project_name='civi_libero',
        model=model, data=CiviData(repo_id='forcebench_weight_sort'),
        weight_loader=weight_loaders.CheckpointWeightLoader(
            '/home/djhpc/.cache/openpi/openpi-assets/checkpoints/pi0_base/params'),
        freeze_filter=model.get_freeze_filter(), ema_decay=None, batch_size=4,
        fsdp_devices=int(os.environ.get('PI0_FSDP_DEVICES', '2')),
        num_workers=0, num_train_steps=20000, seed=42,
        lr_schedule=optimizer.CosineDecaySchedule(decay_steps=20000),
        checkpoint_base_dir=str(RUN / 'weights'), assets_base_dir=str(RUN / 'assets'),
        save_interval=1000, keep_period=5000, log_interval=20, wandb_enabled=False,
        resume=True,
        policy_metadata={'task': 'forcebench_weight_sort', 'method': RUN.name,
                         'action_representation': 'absolute_tcp_xyz_rpy_gripper', 'action_horizon': 50,
                         'civi_protocol': str(RUN / 'protocol.json')},
    )


def make_loader(dataset, cfg, data_config, data_sharding, *, validation=False):
    count = math.ceil(len(dataset) / cfg.batch_size) if validation else None
    if validation:
        dataset = PaddedValidation(dataset, cfg.batch_size)
    transformed = data_loader.transform_dataset(dataset, data_config)
    loader = data_loader.TorchDataLoader(
        transformed, local_batch_size=cfg.batch_size, sharding=data_sharding,
        shuffle=not validation, num_batches=count, num_workers=0, seed=cfg.seed,
    )
    return data_loader.DataLoaderImpl(data_config, loader)


def validation_step(state, rng, batch):
    observation, actions = batch
    if jax.device_count() == 1:
        def evaluate(index):
            model = nnx.merge(state.model_def, state.params)
            model.eval()
            obs, act = jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x, index, 1), batch)
            return jnp.mean(model.compute_loss(jax.random.fold_in(rng,index), obs, act, train=False), axis=-1)[0]
        return jax.lax.map(evaluate, jnp.arange(actions.shape[0]))
    model = nnx.merge(state.model_def, state.params)
    model.eval()
    return jnp.mean(model.compute_loss(rng, observation, actions, train=False), axis=-1)


def accumulated_train_step(cfg, rng, state, batch):
    """Average four microbatch gradients, then clip/update the optimizer once."""
    count = batch[1].shape[0]
    params = state.params.filter(cfg.trainable_filter)
    initial = (jax.tree.map(jnp.zeros_like, params), jnp.array(0., jnp.float32))
    step_rng = jax.random.fold_in(rng, state.step)
    def accumulate(carry, index):
        model = nnx.merge(state.model_def, state.params)
        model.train()
        observation, actions = jax.tree.map(lambda x: jax.lax.dynamic_slice_in_dim(x,index,1), batch)
        def loss_fn(model):
            return jnp.mean(model.compute_loss(jax.random.fold_in(step_rng,index), observation, actions, train=True))
        loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0,cfg.trainable_filter))(model)
        total, loss_sum = carry
        return (jax.tree.map(jnp.add,total,grads),loss_sum+loss), None
    (grads,loss),_ = jax.lax.scan(accumulate,initial,jnp.arange(count))
    grads = jax.tree.map(lambda g:g/count,grads)
    updates,opt_state = state.tx.update(grads,state.opt_state,params)
    model = nnx.merge(state.model_def,state.params)
    nnx.update(model,optax.apply_updates(params,updates))
    new_params = nnx.state(model)
    result = dataclasses.replace(state,step=state.step+1,params=new_params,opt_state=opt_state)
    if state.ema_decay is not None:
        result = dataclasses.replace(result,ema_params=jax.tree.map(
            lambda old,new:state.ema_decay*old+(1-state.ema_decay)*new,state.ema_params,new_params))
    return result,dict(loss=loss/count,grad_norm=optax.global_norm(grads))


def verify_data():
    protocol = json.loads((RUN / 'protocol.json').read_text())
    training, validation = Dataset('train'), Dataset('val')
    assert not set(training.ids) & set(validation.ids)
    assert len(training.ids) == 180 and len(validation.ids) == 20
    for dataset in (training, validation):
        for index in (0, len(dataset)-1):
            sample = dataset[index]
            assert sample['actions'].shape == (50, 7)
            assert sample['observation/state'].shape == (7,)
            assert sample['observation/image'].shape == (224,224,3)
            assert sample['observation/wrist_image'].shape == (224,224,3)
            assert np.isfinite(sample['actions']).all()
    print(f'DATA_VERIFIED train={len(training)} val_sample={len(validation)}', flush=True)


def main():
    logging.basicConfig(level=logging.INFO)
    upstream.init_logging()
    torch.set_num_threads(4)
    cfg = make_config()
    protocol = json.loads((RUN / 'protocol.json').read_text())
    assert jax.device_count() == cfg.fsdp_devices, jax.devices()
    jax.config.update('jax_compilation_cache_dir', str(Path.home() / '.cache/jax'))
    print('DEVICES', jax.devices(), flush=True)
    print('TRAIN_CONFIG', cfg, flush=True)
    write_json(RUN / 'status.json', {'state': 'initializing', 'optimizer_steps': 0, 'gpus': [int(x) for x in __import__('os').environ['CUDA_VISIBLE_DEVICES'].split(',')]})
    mesh = sharding.make_mesh(cfg.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    train_data, val_data = Dataset('train'), Dataset('val')
    train_loader = make_loader(train_data, cfg, dc, data_sharding)
    val_loader = make_loader(val_data, cfg, dc, data_sharding, validation=True)
    train_iter = iter(train_loader)
    batch = next(train_iter)
    assert batch[1].shape == (4, 50, 32)
    latest_manager, resuming = checkpoints.initialize_checkpoint_dir(
        cfg.checkpoint_dir, keep_period=cfg.keep_period, overwrite=False, resume=True)
    rng, init_rng = jax.random.split(jax.random.key(cfg.seed))
    state, state_sharding = upstream.init_train_state(cfg, init_rng, mesh, resume=resuming)
    if resuming:
        state = checkpoints.restore_state(latest_manager, state, train_loader)
        # Orbax restores saved device placement. Repartition after every restore,
        # including a single-GPU checkpoint resumed on the original two-GPU mesh.
        state = jax.device_put(state, state_sharding)
        print('RESTORED_OPTIMIZER_STEP', int(state.step), 'FSDP_DEVICES', cfg.fsdp_devices, flush=True)
    jax.block_until_ready(state)
    groups = {}
    for name, tensor in __import__('flax.traverse_util', fromlist=['flatten_dict']).flatten_dict(
            state.params.filter(cfg.trainable_filter).to_pure_dict(), sep='/').items():
        group = 'lora' if 'lora' in name else ('vision' if '/img/' in name else 'projections_and_other')
        groups[group] = groups.get(group, 0) + int(np.prod(tensor.shape))
    assert groups.get('lora', 0) > 0
    write_json(RUN / 'trainable_parameters.json', groups)
    print('TRAINABLE_PARAMETERS', groups, flush=True)
    update = accumulated_train_step if cfg.fsdp_devices == 1 else upstream.train_step
    train_step = jax.jit(functools.partial(update, cfg),
                         in_shardings=(replicated, state_sharding, data_sharding),
                         out_shardings=(state_sharding, replicated), donate_argnums=(1,))
    val_step = jax.jit(validation_step, in_shardings=(state_sharding, replicated, data_sharding),
                       out_shardings=replicated)
    val_key = jax.random.key(protocol['validation']['fixed_noise_seed'])
    # Compile/evaluate one holdout batch before the long training run.
    with sharding.set_mesh(mesh):
        smoke = np.asarray(val_step(state, jax.random.fold_in(val_key, 0), next(iter(val_loader))))
    assert np.isfinite(smoke).all()
    print('VALIDATION_SMOKE', float(smoke.mean()), flush=True)
    selection_path = RUN / 'selection.json'
    selection = json.loads(selection_path.read_text()) if resuming and selection_path.exists() else {
        'best_loss': None, 'best_step': None, 'validations_since_best': 0, 'validation_history': []}
    start = time.monotonic()
    start_step = int(state.step)
    log_start = start
    losses = []
    stop_reason = 'max_steps'

    def save(manager, number, directory):
        checkpoints.save_state(manager, state, train_loader, number)
        manager.wait_until_finished()
        write_json(Path(directory) / str(number) / 'assets/civi_protocol.json', protocol)

    for _ in range(start_step, cfg.num_train_steps):
        with sharding.set_mesh(mesh):
            state, info = train_step(rng, state, batch)
        values = {key: float(value) for key, value in jax.device_get(info).items()}
        if not all(math.isfinite(value) for value in values.values()):
            raise FloatingPointError(f'Non-finite training metrics: {values}')
        step = int(state.step)
        losses.append(values['loss'])
        if step == start_step + 1 or step % cfg.log_interval == 0:
            now = time.monotonic()
            status = {'state': 'training', 'optimizer_steps': step, 'max_steps': cfg.num_train_steps,
                      'gpus': [int(x) for x in __import__('os').environ['CUDA_VISIBLE_DEVICES'].split(',')], 'batch_size': cfg.batch_size,
                      'gradient_accumulation_steps': cfg.batch_size if cfg.fsdp_devices == 1 else 1,
                      'loss': float(np.mean(losses)), 'grad_norm': values['grad_norm'],
                      'steps_per_second': len(losses) / max(now - log_start, 1e-9),
                      'elapsed_seconds': now - start, 'best_step': selection['best_step'],
                      'best_validation_loss': selection['best_loss']}
            write_json(RUN / 'status.json', status)
            print('TRAIN', json.dumps(status), flush=True)
            losses = []
            log_start = now
        if step % cfg.save_interval == 0 or step == cfg.num_train_steps:
            total = 0.0
            for index, val_batch in enumerate(val_loader):
                with sharding.set_mesh(mesh):
                    per_example = np.asarray(val_step(state, jax.random.fold_in(val_key, index), val_batch))
                valid = min(cfg.batch_size, len(val_data) - index * cfg.batch_size)
                total += float(per_example[:valid].sum())
            val_loss = total / len(val_data)
            if not math.isfinite(val_loss):
                raise FloatingPointError(f'Non-finite validation loss: {val_loss}')
            improved = selection['best_loss'] is None or val_loss < selection['best_loss'] - 0.0001
            if improved:
                selection.update(best_loss=val_loss, best_step=step, validations_since_best=0)
            else:
                selection['validations_since_best'] += 1
            selection['validation_history'].append({'optimizer_steps': step, 'loss': val_loss})
            save(latest_manager, step, cfg.checkpoint_dir)
            write_json(selection_path, selection)
            print('VALIDATION', json.dumps({'optimizer_steps': step, 'loss': val_loss, 'improved': improved,
                                            'validations_since_best': selection['validations_since_best']}), flush=True)
            log_start = time.monotonic()
        batch = next(train_iter)
    latest_manager.wait_until_finished()
    selection.update(checkpoint=str(cfg.checkpoint_dir / str(int(state.step))), selection='final_optimizer_step')
    write_json(selection_path, selection)
    write_json(RUN / 'status.json', {'state': 'training_complete', 'optimizer_steps': int(state.step),
                                    'stop_reason': stop_reason, 'selection': selection})
    write_json(RUN / 'complete.json', {'optimizer_steps': int(state.step), 'stop_reason': stop_reason,
                                      'selection': selection})
    print('TRAINING_COMPLETE', int(state.step), stop_reason, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify-data', action='store_true')
    args = parser.parse_args()
    if args.verify_data:
        verify_data()
    else:
        try:
            main()
        except BaseException as error:
            old = json.loads((RUN / 'status.json').read_text()) if (RUN / 'status.json').exists() else {}
            write_json(RUN / 'status.json', {**old, 'state': 'failed', 'error': repr(error)})
            raise
