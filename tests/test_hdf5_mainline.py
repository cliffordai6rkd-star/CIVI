"""Portable real-data ingestion, checkpoint preprocessing and mainline compatibility."""
import copy
import io
import json
from types import SimpleNamespace
import h5py
import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader
import yaml

from diffusion_policy.common.wrench_filter import first_order_lowpass, relative_time_seconds
from diffusion_policy.common.wrench_stream import WrenchObservationStream
from diffusion_policy.common.observation_stream import CheckpointObservationStream
from diffusion_policy.dataset.hdf5_dataset import HDF5TrajectoryDataset
from diffusion_policy.training.hdf5_data import prepare, teacher_config
from diffusion_policy.training.policy_models import BaselinePolicy, TeacherPolicy, checkpoint_metadata, clip_actions, export_teacher, sample_action


@pytest.fixture
def recording(tmp_path):
    config=yaml.safe_load(open('diffusion_policy/config/hdf5_two_camera.yaml'))
    config.update(files=[str(tmp_path/'demo.h5')],episode_group='episodes/*',
        cameras={'side':'camera/outside','wrist':'camera/hand'}, action_key='commands',
        validation_episodes=[2,3])
    config['wrench'].update(source_key='sensor/raw',timestamp_key='clock',timestamp_unit='ns')
    config['wrench']['filter']['cutoff_hz']=2.
    count=24
    clock=1_787_380_170_640_629_000+np.cumsum(np.array([0]+[50_000_000+(i%3)*100_000 for i in range(count-1)],np.int64))
    raw=np.zeros((count,6),np.float32)
    raw[3:17,0]=20
    raw[:,3]=np.linspace(-3,6,count)
    with h5py.File(config['files'][0],'w') as file:
        for i in range(4):
            ep=file.create_group(f'episodes/e{i}')
            ep['commands']=np.arange(count*8,dtype=np.float32).reshape(count,8)/100+i*3
            ep['clock']=clock
            ep['sensor/raw']=raw+i
            ep['camera/outside']=np.full((count,16,16,3),30+i,np.uint8)
            ep['camera/hand']=np.full((count,3,16,16),130+i,np.uint8)
            ep['camera/ignored']=np.full((3,8,8,3),255,np.uint8)
    config_path=tmp_path/'data.yaml'
    config_path.write_text(yaml.safe_dump(config))
    return config,config_path,raw,clock


def test_two_cameras_batch_windows_partition_and_padding(recording):
    config,_,_,_=recording
    data=HDF5TrajectoryDataset(config)
    batch=next(iter(DataLoader(data,batch_size=3,num_workers=2)))
    assert set(batch['obs'])=={'side','wrist','wrench','contact_phase'}
    assert batch['obs']['side'].shape==(3,2,3,224,224)
    assert batch['obs']['wrench'].shape==(3,2,20,6)
    assert batch['action'].shape==(3,9,8)
    torch.testing.assert_close(batch['obs']['side'][0],torch.full((2,3,224,224),30/255))
    torch.testing.assert_close(batch['obs']['wrist'][0],torch.full((2,3,224,224),130/255))
    assert not batch['action_valid'][0,0]
    assert batch['obs']['wrench'][0,0,:-1].count_nonzero()==0
    assert set(data.training_episode_ids).isdisjoint(data.get_validation_dataset().validation_episode_ids)
    val=data.get_validation_dataset()
    assert {val.samples[i][0] for i in val.indices}=={2,3}
    assert data[23]['action_valid'].sum()==2


@pytest.mark.parametrize('time_mode',['timestamps','fixed_rate'])
def test_filter_matches_episode_reference_and_checkpoint_replay(recording,tmp_path,time_mode):
    config,_,raw,clock=recording
    config['wrench']['filter']['time_mode']=time_mode
    config['wrench']['scale']=[2,1,1,1,1,1]
    config['wrench']['bias']=[1,0,0,0,0,0]
    data=HDF5TrajectoryDataset(config)
    saved=tmp_path/'policy.pt'
    torch.save({'metadata':{'observation_preprocessing':data.preprocessing}},saved)
    stream=WrenchObservationStream.from_checkpoint(saved)
    for ep_id in range(4):
        stream.reset()
        values=raw+ep_id
        physical=values*np.asarray(config['wrench']['scale'])-np.asarray(config['wrench']['bias'])
        times=relative_time_seconds(clock,'ns') if time_mode=='timestamps' else np.arange(len(clock))/20
        reference=first_order_lowpass(times,physical,2).astype(np.float32)
        expected=data.episodes[ep_id]
        np.testing.assert_allclose(expected['wrench'][:,-1],reference,rtol=1e-6,atol=1e-6)
        for t,(value,stamp) in enumerate(zip(values,clock)):
            history,phase=stream.step(value,stamp)
            np.testing.assert_array_equal(history,expected['wrench'][t])
            assert phase==expected['phase'][t]
        assert expected['phase'].max()==2
        assert expected['wrench'][0,:-1].sum()==0


def test_complete_observation_adapter_matches_dataloader_at_every_step(recording,tmp_path):
    config,_,_,_=recording
    dataset=HDF5TrajectoryDataset(config,'all')
    path=tmp_path/'best.pt'
    torch.save(dict(metadata=dict(observation_preprocessing=dataset.preprocessing)),path)
    stream=CheckpointObservationStream(path)
    for episode in (0,1):
        stream.reset()
        with h5py.File(config['files'][0]) as file:
            group=file[f'episodes/e{episode}']
            for t in range(24):
                cameras={k:group[v][t] for k,v in config['cameras'].items()}
                actual=stream.step(cameras,group['sensor/raw'][t],group['clock'][t])
                expected=dataset[episode*24+t]['obs']
                for key,value in expected.items():
                    torch.testing.assert_close(actual[key][0],value,rtol=0,atol=0)


def test_no_future_sensor_leak_and_train_only_statistics(recording):
    config,_,_,_=recording
    before=HDF5TrajectoryDataset(config)
    norm=before.get_normalizer().state_dict()
    with h5py.File(config['files'][0],'r+') as file:
        file['episodes/e0/sensor/raw'][16:]=1000
        for ep in ('e2','e3'):
            file[f'episodes/{ep}/commands'][:]=2000
            file[f'episodes/{ep}/sensor/raw'][:]=2000
    changed=HDF5TrajectoryDataset(config)
    np.testing.assert_array_equal(before.episodes[0]['wrench'][:16],changed.episodes[0]['wrench'][:16])
    np.testing.assert_array_equal(before.episodes[0]['phase'][:16],changed.episodes[0]['phase'][:16])
    # Restore the changed TRAIN rows; only the held-out data now differs.
    with h5py.File(config['files'][0],'r+') as file:
        original=recording[2]
        file['episodes/e0/sensor/raw'][:]=original
    changed=HDF5TrajectoryDataset(config)
    for key,value in norm.items():
        torch.testing.assert_close(value,changed.get_normalizer().state_dict()[key],rtol=0,atol=0)


def test_one_episode_per_file_and_encoded_frames(recording,tmp_path):
    config,_,raw,clock=recording
    config.update(files=[str(tmp_path/'single_*.h5')],episode_group='/',validation_episodes=[1])
    buffer=io.BytesIO();Image.fromarray(np.full((12,12,3),70,np.uint8)).save(buffer,format='PNG')
    encoded=np.frombuffer(buffer.getvalue(),np.uint8)
    for i in range(2):
        with h5py.File(tmp_path/f'single_{i}.h5','w') as file:
            file['commands']=np.ones((24,8),np.float32)
            file['clock']=clock;file['sensor/raw']=raw
            for key in config['cameras'].values():
                images=file.create_dataset(key,(24,),dtype=h5py.vlen_dtype(np.dtype('uint8')))
                for t in range(24):images[t]=encoded
    batch=HDF5TrajectoryDataset(config)[0]
    torch.testing.assert_close(batch['obs']['side'],torch.full((2,3,224,224),70/255))


def test_invalid_mapping_and_unsynchronized_rows_fail(recording):
    config,_,_,_=recording
    bad=copy.deepcopy(config);bad['cameras']['extra']='camera/ignored'
    with pytest.raises(ValueError,match='exactly two'):HDF5TrajectoryDataset(bad)
    bad=copy.deepcopy(config);bad['cameras']['side']='camera/ignored'
    with pytest.raises(ValueError,match='aligned'):HDF5TrajectoryDataset(bad)
    bad=copy.deepcopy(config);bad['validation_episodes']=[1,1]
    with pytest.raises(ValueError,match='distinct'):HDF5TrajectoryDataset(bad)


def test_prepare_checkpoint_and_native_teacher_keep_filter_contract(recording,tmp_path):
    config,path,_,_=recording
    out=tmp_path/'cache'
    prepare(path,out,'robot_task','unused-dino-for-cpu-data-tests')
    metadata=torch.load(out/'metadata.pt',weights_only=True)
    assert metadata['action_dim']==8 and metadata['action_clip'] is None
    assert metadata['windows'].shape==(96,2)
    assert metadata['training_episodes']==metadata['validation_episodes']==2
    assert metadata['teacher_config']['policy']['force_temporal_encoder']=='lstm'
    assert metadata['teacher_config']['policy']['cross_attn_query']=='image'
    assert metadata['teacher_config']['policy']['cross_attn_layers']==2
    assert metadata['teacher_config']['policy']['force_encoder_layers']==2
    assert metadata['teacher_config']['policy']['freeze_dino_backbone']
    value=torch.tensor([[-3.,4.]])
    torch.testing.assert_close(clip_actions(value,metadata),value)
    saved=dict(metadata=checkpoint_metadata(metadata))
    torch.save(saved,tmp_path/'best.pt')
    replay=WrenchObservationStream.from_checkpoint(tmp_path/'best.pt')
    assert replay.config==config['wrench']
    # Export format used by response distillation retains the same contract.
    export_teacher(tmp_path,SimpleNamespace(native=torch.nn.Linear(1,1)),metadata,1,{'method':'teacher'})
    import dill
    native=torch.load(tmp_path/'best_native.ckpt',pickle_module=dill,weights_only=False)
    assert native['metadata']['observation_preprocessing']==saved['metadata']['observation_preprocessing']
    prepare(path,out,'robot_task','unused-dino-for-cpu-data-tests')  # idempotent cache reuse
    altered=copy.deepcopy(config);altered['wrench']['filter']['cutoff_hz']=3.
    path.write_text(yaml.safe_dump(altered))
    with pytest.raises(ValueError,match='different HDF5'):prepare(path,out,'robot_task','unused')


def test_actual_action_model_forward_backward_and_ddim_support_eight_actions(recording,tmp_path):
    _,path,_,_=recording
    torch.set_num_threads(2)
    prepare(path,tmp_path/'cache','robot_task','unused')
    meta=torch.load(tmp_path/'cache/metadata.pt',weights_only=True)
    meta['model_config']=dict(n_emb=32,n_head=4,n_layer=1,n_cond_layers=1)
    model=BaselinePolicy(meta,'dp-t')
    features=torch.randn(2,2,2,196,768)
    prediction=model(torch.randn(2,9,8),torch.tensor([1,2]),features)
    loss=prediction.square().mean();loss.backward()
    assert torch.isfinite(loss) and model.image_projection.weight.grad is not None
    from diffusers import DDIMScheduler
    model.eval()
    output=sample_action(model,DDIMScheduler.from_config(meta['scheduler_config']),features,
                        torch.Generator().manual_seed(42),8)
    assert output.shape==(2,9,8) and torch.isfinite(output).all()


def test_teacher_renderer_and_independent_head_mainline(recording,monkeypatch):
    from diffusion_policy.model.vision.response_renderer import FullpatchRenderer
    from diffusion_policy.model.vision.independent_response_mask import IndependentResponseMask, ResponseMaskedRenderer
    from diffusion_policy.model.vision.wrench_preprocessing import WrenchPreprocessor
    from transformers import AutoModel
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    class FakeBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config=SimpleNamespace(hidden_size=768,num_register_tokens=0,patch_size=16)
            self.weight=torch.nn.Parameter(torch.ones(1))
        def forward(self,pixel_values):
            patches=torch.nn.functional.adaptive_avg_pool2d(pixel_values,(14,14)).mean(1).flatten(1)
            patches=patches[...,None].expand(-1,-1,768)*self.weight
            return SimpleNamespace(last_hidden_state=torch.cat([patches[:,:1],patches],1))
    monkeypatch.setattr(AutoModel,'from_pretrained',lambda *a,**kw:FakeBackbone())
    config=recording[0]
    data=HDF5TrajectoryDataset(config)
    teacher=instantiate(OmegaConf.create(teacher_config(data,'unused')['policy']))
    teacher.normalizer.load_state_dict(data.get_normalizer().state_dict())
    sample=data[15]
    obs={key:value[None] for key,value in sample['obs'].items()}
    loss=teacher.compute_loss(dict(obs=obs,action=sample['action'][None]))
    loss.backward()
    assert torch.isfinite(loss) and teacher.obs_encoder.wrench_projection.weight.grad is not None
    teacher.eval().requires_grad_(False)
    for p in teacher.parameters():p.grad=None
    renderer=FullpatchRenderer(teacher)
    head=IndependentResponseMask().eval().requires_grad_(False)
    assert not ({id(p) for p in head.parameters()} & {id(p) for p in renderer.parameters()})
    model=ResponseMaskedRenderer(renderer,mask=head)
    rgb=torch.stack([obs[k] for k in data.camera_keys],dim=2)
    normalized,_,_=WrenchPreprocessor.from_policy(teacher)(obs)
    patches=torch.randn(1,2,2,196,768)
    gate=obs['contact_phase']==2
    rendered=model(rgb,patches,normalized,gate)
    (rendered[gate]-.5).square().mean().backward()
    assert renderer.delta.weight.grad is not None
    assert all(p.grad is None for p in head.parameters())
    assert all(p.grad is None for p in renderer.force_encoder.parameters())
    assert rendered.shape==rgb.shape and (rendered-rgb).abs().max()<=.080001
