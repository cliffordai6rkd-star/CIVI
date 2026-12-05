"""ForceBench DP policies and the shared causal RGB service for pi0."""
import argparse
from collections import deque
import copy
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'third_party/forcebench')]
import msgpack
import numpy as np
import torch
from diffusers import DDIMScheduler
from websockets.sync.server import serve
from diffusion_policy.training.policy_models import make_policy, sample_action, TeacherPolicy
from diffusion_policy.model.vision.imagenet_vit_patches import ImageNetViTPatches
from diffusion_policy.model.vision.response_renderer import load_model
from diffusion_policy.model.vision.wrench_preprocessing import WrenchPreprocessor
from diffusion_policy.training.data import render_current
from tools.forcebench.teacher_server import TeacherSession, sha256
from tools.forcebench.image_preprocessing import image_preprocessing_config
from forcebench.policy_api import POLICY_CONTRACT, CANONICAL_ACTION_SPACE
from forcebench.policy_transport import _pack_numpy, _unpack_numpy


def load_teacher(path, dino, device):
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    metadata = copy.deepcopy(saved['metadata'])
    metadata['teacher_config']['policy']['dino_model_name_or_path'] = str(dino)
    metadata['teacher_config']['dino_model_path'] = str(dino)
    model = TeacherPolicy(metadata)
    model.load_state_dict(saved['ema_model'], strict=True)
    return model.native.to(device).eval().requires_grad_(False), metadata


class RGBRenderer:
    def __init__(self, teacher, checkpoint):
        self.teacher = teacher
        self.model = load_model(teacher, checkpoint)
        self.wrench = WrenchPreprocessor.from_policy(teacher).eval()

    def __call__(self, obs, images):
        _, native = self.teacher.obs_encoder._encode_dino(images)
        normalized, _, _ = self.wrench({'wrench': obs['wrench']})
        rendered = render_current(self.model, images[None], native.half()[None],
                                  normalized[:, -1], obs['contact_phase'][:, -1] == 2)[0]
        # Offline policy data are rounded uint8. Preserve that quantization online.
        return rendered.mul(255).round().byte().float().div(255)


class DPSession(TeacherSession):
    def __init__(self, policy, metadata, encoder, method, seed, renderer=None, image_preprocessing='lerobot_av1', gripper_ema_alpha=1.0, execution_steps=1):
        super().__init__(policy, metadata, seed, image_preprocessing, gripper_ema_alpha, execution_steps)
        self.policy, self.encoder, self.method, self.renderer = policy, encoder, method, renderer
        self.scheduler = DDIMScheduler.from_config(metadata['scheduler_config'])
        self.scheduler.register_to_config(clip_sample=False)
        self.inference_steps = metadata['diffusion_inference_steps']

    @torch.inference_mode()
    def infer(self, request):
        encode = self.needs_visual_observation(request)
        obs = self.observe(request, process_images=encode)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            if encode:
                images = torch.stack([obs[key][0, -1] for key in self.stream.config['camera_keys']])
                if self.renderer is not None:
                    images = self.renderer(obs, images)
                current = self.encoder(images).half()
                self.patches.append(current)
                while len(self.patches) < self.patches.maxlen:
                    self.patches.append(current)
            if not self.action_queue:
                features = torch.stack(list(self.patches))[None]
                predicted = sample_action(self.policy, self.scheduler, features, self.generator,
                                          self.inference_steps, obs['wrench'] if self.method == 'dp-force' else None)
                start = self.policy.action_start_index
                self.buffer_actions(predicted[0, start:start+self.execution_steps].float().cpu().numpy(), request)
        action = self.execute_next_action()
        if action.shape != (1, 7) or not np.isfinite(action).all():
            raise ValueError('Invalid absolute TCP action')
        return dict(contract=POLICY_CONTRACT, action_space=CANONICAL_ACTION_SPACE,
                    control_rate_hz=15., actions=action)


class RGBSession(TeacherSession):
    """pi0 calls this every tick, including ticks executing a buffered action."""
    def __init__(self, owner, metadata, renderer):
        super().__init__(owner, metadata)
        self.renderer = renderer

    @torch.inference_mode()
    def infer(self, request):
        obs = self.observe(request, process_images=(
            request.get('render_images', True) or not self.lazy_visuals))
        if not request.get('render_images', True):
            return dict(step=request['step'], observed=True)
        images = torch.stack([obs[key][0, -1] for key in self.stream.config['camera_keys']])
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            if self.renderer is not None:
                images = self.renderer(obs, images)
        pixels = images.mul(255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        return dict(step=request['step'], images={'main': pixels[0], 'wrist': pixels[1]})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--method', required=True, choices=('rgb','imagenet_dp_t','imagenet_dp_force',
                                                     'dino_dp','civi_dp_dino','civi_dp_imagenet'))
    p.add_argument('--teacher', type=Path)
    p.add_argument('--renderer', type=Path)
    p.add_argument('--dino', type=Path, required=True)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--policy-seed', type=int, default=42)
    p.add_argument('--gripper-ema-alpha', type=float, default=1.0)
    p.add_argument('--execution-steps', type=int, choices=range(1,9), default=1)
    p.add_argument('--port-file', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    saved = torch.load(args.checkpoint, weights_only=True, mmap=True, map_location='cpu')
    metadata = saved['metadata']
    renderer = None
    native = None
    if args.renderer is not None:
        native, _ = load_teacher(args.teacher, args.dino, args.device)
        renderer = RGBRenderer(native, args.renderer)
    if args.method == 'rgb':
        owner = native if native is not None else torch.nn.Linear(1, 1).to(args.device)
        factory = lambda: RGBSession(owner, metadata, renderer)
    else:
        method = 'dp-force' if args.method == 'imagenet_dp_force' else 'dp-t'
        expected_encoder = ('DINOv3 ViT-B/16' if args.method in ('dino_dp','civi_dp_dino')
                            else 'torchvision/vit_b_16/IMAGENET1K_V1')
        if metadata.get('policy_visual_encoder') != expected_encoder:
            raise ValueError('Checkpoint visual encoder does not match the requested method')
        model = make_policy(metadata, method)
        model.load_state_dict(saved['ema_model'], strict=True)
        model = model.to(args.device).eval().requires_grad_(False)
        if args.method in ('dino_dp', 'civi_dp_dino'):
            if native is not None:
                encoder = lambda images: native.obs_encoder._encode_dino(images)[1]
            else:
                from transformers import AutoModel
                backbone = AutoModel.from_pretrained(str(args.dino), local_files_only=True).to(args.device).eval().requires_grad_(False)
                mean = torch.tensor([.485,.456,.406], device=args.device)[None,:,None,None]
                std = torch.tensor([.229,.224,.225], device=args.device)[None,:,None,None]
                first = 1 + int(getattr(backbone.config, 'num_register_tokens', 0))
                encoder = lambda images: backbone(pixel_values=(images-mean)/std).last_hidden_state[:,first:]
        else:
            backbone = ImageNetViTPatches().to(args.device).eval().requires_grad_(False)
            encoder = (lambda images: backbone.cls_and_patches(images)[0]) if method == 'dp-force' else backbone
        factory = lambda: DPSession(model, metadata, encoder, method, args.policy_seed, renderer,
                                   gripper_ema_alpha=args.gripper_ema_alpha, execution_steps=args.execution_steps)
    identity = dict(method=args.method, checkpoint_sha256=sha256(args.checkpoint),
                    renderer_sha256=sha256(args.renderer) if args.renderer else None,
                    teacher_sha256=sha256(args.teacher) if args.teacher else None,
                    policy_seed=args.policy_seed, execution_steps=args.execution_steps, transport_execution_steps=1,
                    image_preprocessing=image_preprocessing_config(),
                    action_space=CANONICAL_ACTION_SPACE, control_rate_hz=15., gripper_ema_alpha=args.gripper_ema_alpha)
    lock = threading.Lock()
    def handler(socket):
        session = factory()
        socket.send(msgpack.packb(identity))
        for data in socket:
            request = msgpack.unpackb(data, object_hook=_unpack_numpy)
            with lock:
                result = session.infer(request)
            socket.send(msgpack.packb(result, default=_pack_numpy))
    with serve(handler, '127.0.0.1', 0, compression=None, max_size=None) as server:
        args.port_file.with_suffix('.metadata.json').write_text(json.dumps(identity, indent=2)+'\n')
        args.port_file.write_text(str(server.socket.getsockname()[1])+'\n')
        print(json.dumps(dict(state='ready', **identity)), flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
