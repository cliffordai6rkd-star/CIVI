"""Validate the saved independent-mask renderer in the live RGB path."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'third_party/forcebench')]
import h5py
import torch
from forcebench.policy_api import PolicyObservation
from tools.forcebench.matrix_server import RGBRenderer,load_teacher
from tools.forcebench.teacher_server import TeacherSession,sha256


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True);p.add_argument('--dino',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    teacher,meta=load_teacher(a.run/'distill_benchmark_20261202/teacher.pt',a.dino,'cuda:0')
    renderer=RGBRenderer(teacher,a.checkpoint)
    assert not {id(x) for x in renderer.model.mask.parameters()} & {id(x) for x in renderer.model.renderer.parameters()}
    session=TeacherSession(teacher,meta,image_preprocessing='raw');rows=[]
    with h5py.File(a.run/'hdf5/episode_000000.h5') as h:
        for t in range(151):
            req=PolicyObservation(step=t,rollout_id='renderer-smoke',state=h['state'][t],main_image=h['image'][t],
                wrist_image=h['wrist_image'][t],eef_wrench=h['wrench'][t],prompt='Weight Sort').canonical_request()
            obs=session.observe(req)
            if t not in (0,80,100,150):continue
            images=torch.stack([obs[k][0,-1] for k in ['side','wrist']])
            with torch.autocast('cuda',dtype=torch.bfloat16):result=renderer(obs,images)
            assert result.shape==images.shape and torch.isfinite(result).all()
            active=bool(obs['contact_phase'][0,-1]==2)
            pixels=result.mul(255).round().byte();original=images.mul(255).round().byte()
            changes=int(pixels.ne(original).sum())
            if not active:assert changes==0
            rows.append(dict(frame=t,contact=active,changed_channel_values=changes))
    assert any(row['contact'] and row['changed_channel_values']>0 for row in rows)
    a.output.write_text(json.dumps(dict(passed=True,checkpoint_sha256=sha256(a.checkpoint),
        scope='current renderer snapshot integration; final evaluation waits for completed renderer',frames=rows),indent=2)+'\n')
    print('RENDERER_SMOKE_PASSED',rows,flush=True)


if __name__=='__main__':main()
