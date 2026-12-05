"""Action models shared by the teacher and ImageNet student policies."""
import torch
from torch import nn
import hydra
from omegaconf import OmegaConf
from diffusion_policy.model.diffusion.context_transformer_for_diffusion import ContextTransformerForDiffusion

class BaselinePolicy(nn.Module):
    def __init__(self, metadata, method):
        super().__init__()
        self.method=method
        config=metadata['model_config'];width=config['n_emb']
        self.image_projection=nn.Linear(768,width)
        self.observation_position=nn.Parameter(torch.empty(1,2,1,1,width))
        self.camera_embedding=nn.Parameter(torch.empty(1,1,2,1,width))
        self.image_modality=nn.Parameter(torch.empty(1,1,1,1,width))
        self.context_norm=nn.LayerNorm(width)
        for parameter in (self.observation_position,self.camera_embedding,self.image_modality):
            nn.init.normal_(parameter,std=.02)
        self.action_dim=int(metadata.get('action_dim', metadata['action_scale'].numel()))
        self.model=ContextTransformerForDiffusion(input_dim=self.action_dim,output_dim=self.action_dim,horizon=metadata['horizon'],
            max_context_tokens=784 if method=='dp-t' else 44,
            p_drop_emb=0.,p_drop_attn=.1,causal_attn=False,**config)
        self.register_buffer('action_scale',metadata['action_scale'].clone())
        self.register_buffer('action_offset',metadata['action_offset'].clone())
        self.horizon=metadata['horizon'];self.action_start_index=metadata['action_start_index']
        self.n_action_steps=metadata['n_action_steps']
        if method=='dp-force':
            self.wrench_projection=nn.Linear(6,width)
            self.wrench_position=nn.Parameter(torch.empty(1,1,20,width))
            self.force_modality=nn.Parameter(torch.empty(1,1,1,width))
            for parameter in (self.wrench_position,self.force_modality):nn.init.normal_(parameter,std=.02)
            self.force_encoder=nn.LSTM(width,width,num_layers=2,batch_first=True,dropout=metadata['force_encoder_dropout'])
            self.register_buffer('wrench_scale',metadata['wrench_scale'].clone())
            self.register_buffer('wrench_offset',metadata['wrench_offset'].clone())

    def context(self, features, wrench=None):
        # CLS features carry one token per camera, preserving the shared axis layout.
        image=self.image_projection(features)+self.observation_position+self.camera_embedding+self.image_modality
        if self.method=='dp-t':return self.context_norm(image.flatten(1,3))
        assert wrench is not None and wrench.shape[1:]==(2,20,6)
        force=self.wrench_projection(wrench*self.wrench_scale+self.wrench_offset)
        force=force+self.wrench_position+self.observation_position[:, :, 0]+self.force_modality
        force,_=self.force_encoder(force.flatten(0,1))
        force=force.reshape(len(features),2,20,-1)
        return self.context_norm(torch.cat([image.flatten(2,3),force],dim=2).flatten(1,2))

    def forward(self, noisy_action, timesteps, features, wrench=None):
        return self.model(noisy_action,timesteps,self.context(features,wrench))

@torch.no_grad()
def sample_action(policy,scheduler,features,generator,inference_steps,wrench=None):
    context=policy.context(features,wrench)
    action=torch.randn((len(features),policy.horizon,policy.action_scale.numel()),device=features.device,generator=generator)
    scheduler.set_timesteps(inference_steps,device=features.device)
    for timestep in scheduler.timesteps:
        epsilon=policy.model(action,timestep,context)
        action=scheduler.step(epsilon,timestep,action,generator=generator).prev_sample
    return (action-policy.action_offset)/policy.action_scale

class TeacherPolicy(nn.Module):
    def __init__(self, metadata):
        super().__init__()
        self.native = hydra.utils.instantiate(OmegaConf.create(metadata['teacher_config']).policy)
        self.native.normalizer.load_state_dict(metadata['normalizer_state'])
        self.register_buffer('action_scale', metadata['action_scale'].clone())
        self.register_buffer('action_offset', metadata['action_offset'].clone())
        self.horizon = self.native.horizon
        self.action_start_index = self.native.action_start_index
        self.n_action_steps = self.native.n_action_steps

    @property
    def model(self):
        return self.native.model

    def context(self, features, auxiliary):
        obs = {key: features[:, :, i] for i, key in enumerate(self.native.image_keys)}
        obs[self.native.wrench_key] = auxiliary[..., :6]
        obs['contact_phase'] = auxiliary[:, :, -1, 6].long()
        return self.native._encode_context(obs, apply_curriculum_mask=False)

    def forward(self, noisy, timesteps, features, auxiliary):
        return self.model(noisy, timesteps, self.context(features, auxiliary))

def make_policy(metadata, method):
    return TeacherPolicy(metadata) if method == 'teacher' else BaselinePolicy(
        metadata, 'dp-force' if method == 'dp-force' else 'dp-t')


def checkpoint_metadata(metadata):
    from diffusion_policy import __version__
    keys = ('model_config', 'horizon', 'action_start_index', 'n_action_steps',
        'scheduler_config', 'diffusion_inference_steps', 'action_scale', 'action_offset',
        'wrench_scale', 'wrench_offset', 'wrench_filter', 'wrench_window', 'wrench_history_steps',
        'force_encoder_layers', 'force_encoder_dropout', 'teacher_config', 'normalizer_state',
        'observation_preprocessing', 'action_dim', 'action_representation', 'action_clip', 'action_transform',
        'training_episode_ids', 'validation_episode_ids', 'split_seed')
    return dict({key: metadata[key] for key in keys if key in metadata}, code_version=__version__)


def clip_actions(action, metadata):
    bounds = metadata.get('action_clip', [-1., 1.])
    if bounds is None:
        return action
    low, high = (torch.as_tensor(v, device=action.device, dtype=action.dtype) for v in bounds)
    return action.clamp(min=low, max=high)


class _ChunkedWriter:
    """Avoid short writes when serializing a tensor larger than Linux's write limit."""
    def __init__(self, stream):
        self.stream = stream

    def write(self, data):
        view = memoryview(data)
        offset = 0
        while offset < len(view):
            written = self.stream.write(view[offset:offset + 64 * 1024 * 1024])
            if not written:
                raise OSError('Short write while saving checkpoint')
            offset += written
        return offset

    def flush(self):
        return self.stream.flush()

    def tell(self):
        return self.stream.tell()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, _ChunkedWriter(stream))
    temporary.replace(path)


def export_teacher(out, policy, metadata, step, protocol):
    import dill
    payload = dict(cfg=OmegaConf.create(metadata['teacher_config']),
        state_dicts={'ema_model': {k: v.detach().cpu() for k, v in policy.native.state_dict().items()}},
        pickles={'optimizer_step': dill.dumps(step)}, protocol=protocol,
        metadata=checkpoint_metadata(metadata))
    temporary = out/'best_native.tmp'
    torch.save(payload, temporary, pickle_module=dill)
    temporary.replace(out/'best_native.ckpt')
