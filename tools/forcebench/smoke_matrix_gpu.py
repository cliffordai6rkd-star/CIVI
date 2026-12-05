"""Check real frozen encoders and online DP sampling on a reserved GPU."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'third_party/forcebench')]
import h5py
import numpy as np
import torch
from diffusers import DDIMScheduler
from forcebench.policy_api import PolicyObservation
from tools.forcebench.matrix_server import DPSession, load_teacher, RGBRenderer
from tools.forcebench.teacher_server import TeacherSession
from diffusion_policy.training.policy_models import make_policy, sample_action
from diffusion_policy.model.vision.imagenet_vit_patches import ImageNetViTPatches
from tools.forcebench.image_preprocessing import LiveImagePreprocessor


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--dino',type=Path,required=True)
    p.add_argument('--gpu',default='1')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();device=f'cuda:{a.gpu}'
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');torch.manual_seed(42)
    teacher,meta=load_teacher(a.run/'distill_benchmark_20261202/teacher.pt',a.dino,device)
    with h5py.File(a.run/'hdf5/episode_000000.h5') as h:
        requests=[PolicyObservation(step=t,rollout_id='audit',state=h['state'][t],main_image=h['image'][t],
            wrist_image=h['wrist_image'][t],eef_wrench=h['wrench'][t],prompt='Weight Sort').canonical_request() for t in range(6)]
    results={}
    encoder=ImageNetViTPatches().to(device).eval()
    for method,feature in [('dp-t',encoder),('dp-force',lambda x:encoder.cls_and_patches(x)[0]),
                           ('dino-dp',lambda x:teacher.obs_encoder._encode_dino(x)[1])]:
        model=make_policy(meta,method).to(device).eval()
        session=DPSession(model,meta,feature,method,42,image_preprocessing='raw')
        stream=TeacherSession(model,meta,42,image_preprocessing='raw')
        for req in requests[:2]:
            served=session.infer(req)['actions']
            obs=stream.observe(req)
        images=torch.stack([obs[key][0] for key in ['side','wrist']],dim=1)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            f=feature(images.flatten(0,1)).half().reshape(1,2,2,-1,768)
            scheduler=DDIMScheduler.from_config(meta['scheduler_config']);scheduler.register_to_config(clip_sample=False)
            # Compare against the session's first-tick RNG, without hidden sampler state.
            req=requests[0]
            served=session.infer(req)['actions']
            o=stream.observe(req)
            im=torch.stack([o[k][0,-1] for k in ['side','wrist']])
            z=feature(im).half()[None,None].expand(-1,2,-1,-1,-1)
            expected=sample_action(model,scheduler,z,torch.Generator(device=device).manual_seed(42),8,
                o['wrench'] if method=='dp-force' else None)[0,1:2].float().cpu().numpy()
        error=float(np.max(np.abs(served-expected)))
        if error>1e-5:raise ValueError(f'{method}: online/offline action mismatch {error}')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            tokens=int(model.context(z,o['wrench'] if method=='dp-force' else None).shape[1])
        results[method]=dict(max_action_difference=error,context_tokens=tokens)
        del model,session,stream
    # This is a codec loopback, not a second compression of formal inputs.
    codec=LiveImagePreprocessor()
    for req in requests:
        images=req['observation']['images'];processed=codec(images)
        assert all(x.shape==(224,224,3) and x.dtype==np.uint8 for x in processed.values())
    results['codec']=dict(frames=6,cameras=2,passed=True)
    results['scope']='implementation smoke with random DP heads and real frozen encoders; not a success score'
    a.output.write_text(json.dumps(results,indent=2)+'\n');print(json.dumps(results),flush=True)


if __name__=='__main__':main()
