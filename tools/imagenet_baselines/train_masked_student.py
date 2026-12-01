"""One 4090 task's independent response mask, fullpatch distillation and ImageNet action policy."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from experiment import ENCODER, MASKED, write

def main():
    config = json.loads(Path(os.environ['CIVI_CHAIN_CONFIG']).read_text())
    model = Path(config['outputs']) / config['task']
    teacher_dir = model/'fdp/runs/20261130_holdout45_patience20_v1'
    run = model/'student_full_patch/runs'/MASKED
    run.mkdir(exist_ok=True, parents=True)
    def stage(name):
        write(run/'status.json', dict(task=config['task'], stage=name, updated=time.time()))
        print(config['task'], name, flush=True)

    stage('waiting_for_teacher')
    while not (teacher_dir/'complete.json').is_file():
        time.sleep(30)
    teacher_path = teacher_dir/'best_native.ckpt'
    assert teacher_path.is_file()
    if config['task'].startswith('s3_') and os.environ.get('CIVI_LOCAL_STUDENT')!='1':
        owner=run/'student_owner'
        try:
            owner.symlink_to('4090')
        except FileExistsError:
            pass
        if os.readlink(owner)=='5090':
            return
    if (run/'wait_for_5090_renderer').exists() and not (run/'renderer_from_5090.json').exists():
        stage('waiting_for_5090_renderer')
        while not (run/'renderer_from_5090.json').is_file():
            time.sleep(20)
    if not (run/'rendered_ready.json').is_file():
        import torch
        from diffusion_policy.training.pipeline import load_teacher
        from diffusion_policy.training.policy_models import save
        from diffusion_policy.training.data import prepare_cache
        from diffusion_policy.training import response as base
        from diffusion_policy.training.data import prepare_dp_data
        from diffusion_policy.training.distill import distill
        from response_head import fit_response_head
        from diffusion_policy.model.vision.independent_response_mask import IndependentResponseMask
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision('high')
        ROOT = Path(config['root'])
        teacher = load_teacher(teacher_path, Path(config['dino']))
        metadata = torch.load(ROOT/'data/metadata.pt', weights_only=True)
        assert metadata['task']==config['task'] and metadata['training_episodes']==45 and metadata['validation_episodes']==5
        cache = run/'cache'
        cache.mkdir(exist_ok=True)
        data = prepare_cache(teacher, metadata, cache, ROOT/'data', teacher_path)
        if (run/'renderer_from_5090.json').is_file():
            best = run/'renderer/best.pt'
            assert (run/'response_head.pt').is_file() and best.is_file()
        else:
            stage('response_head_training')
            base.CHECKPOINT, base.SEED = teacher_path, 61
            latent = cache/'latent'
            latent.mkdir(exist_ok=True)
            if not (latent/'bottleneck.pt').exists():
                base.fit_bottleneck(latent, teacher, data, 32)
            bottle = base.ResponseBottleneck(**torch.load(latent/'bottleneck.pt', weights_only=True)).cuda().eval()
            head_path = run/'response_head.pt'
            if not head_path.exists():
                head, fit, _ = fit_response_head(teacher, data, bottle.basis)
                assert set(fit['train_episode_ids']).issubset(metadata['training_episode_ids'])
                assert set(fit['val_episode_ids']).issubset(metadata['validation_episode_ids'])
                save(head_path, dict(state={k:v.cpu() for k,v in head.state_dict().items()}, fit=fit))
            head = IndependentResponseMask().cuda()
            head.load_state_dict(torch.load(head_path, weights_only=True)['state'])
            args = SimpleNamespace(out=run, teacher=teacher_path, epochs=200, patience=15, min_delta=1e-4,
                                   min_epochs=12, batch=12, seed=61)
            write(run/'protocol.json', dict(task=config['task'], teacher=str(teacher_path),
                  architecture='fullpatch_independent_response', renderer_visual_encoder='DINOv3 ViT-B/16',
                  policy_visual_encoder=ENCODER, training_episode_ids=metadata['training_episode_ids'],
                  validation_episode_ids=metadata['validation_episode_ids'], frozen_response_head=str(head_path),
                  renderer_seed=61, response_mask_from_update=1))
            stage('renderer_training')
            best = distill(args, teacher, data, bottle, response_mask=head)
            selected = torch.load(best, weights_only=True,map_location='cpu')
            assert selected['architecture']=='fullpatch_independent_response'
            assert all(torch.equal(selected['state']['mask.'+k],v.cpu()) for k,v in head.state_dict().items())
        if '--renderer-only' in sys.argv:
            stage('renderer_complete')
            return
        stage('render_dataset')
        dpdata = run/'dp_data'
        if not (dpdata/'fullpatch.json').is_file():
            prepare_dp_data(teacher, metadata, data, dpdata, best)
        generated = torch.load(dpdata/'metadata.pt', weights_only=True)
        for key in ('windows','action','train','val','action_scale','action_offset','frame_indices'):
            assert torch.equal(generated[key], metadata[key])
        write(dpdata/'policy_encoder.json', dict(policy_visual_encoder=ENCODER))
        write(run/'rendered_ready.json', dict(renderer=str(best), teacher=str(teacher_path), data=str(dpdata)))
        # Restart in a clean interpreter to release renderer, teacher and RGB caches before the action DP.
        os.execv(sys.executable,[sys.executable,'-u',__file__])
    if not (run/'dp/complete.json').is_file():
        stage('student_dp_training')
        subprocess.run([sys.executable,'-u',os.environ.get('CIVI_POLICY_TRAINER',str(Path(__file__).with_name('train_policy.py'))),
                       '--method','civi-dp','--data',str(run/'dp_data'),'--out',str(run/'dp')],check=True)
    assert (run/'dp/best.pt').is_file() and (run/'dp/complete.json').is_file()
    stage('training_complete')


if __name__=='__main__':
    main()
