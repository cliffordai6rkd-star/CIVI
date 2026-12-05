"""Serve the trained HDF5 teacher through ForceBench's canonical interface."""
from collections import deque
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import threading
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'third_party/forcebench')]

import msgpack
import numpy as np
import torch
from websockets.sync.server import serve

from diffusion_policy.common.observation_stream import CheckpointObservationStream
from diffusion_policy.training.policy_models import TeacherPolicy
from forcebench.policy_api import (
    CANONICAL_ACTION_SPACE, POLICY_CONTRACT, POLICY_CONTROL_RATE_HZ,
    WRENCH_FILTER, WRENCH_SEMANTICS,
)
from forcebench.policy_transport import _pack_numpy, _unpack_numpy
from tools.forcebench.image_preprocessing import LiveImagePreprocessor, image_preprocessing_config
from tools.forcebench.action_processing import ABSOLUTE, POSITION_DELTA, absolute_tcp_actions, GripperEMA


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


class TeacherSession:
    """Each simulator clone owns its sensor history, patch cache and RNG."""

    def __init__(self, teacher, metadata, seed=42, image_preprocessing='lerobot_av1', gripper_ema_alpha=1.0, execution_steps=1):
        self.teacher = teacher
        self.device = next(teacher.parameters()).device
        self.stream = CheckpointObservationStream({'metadata': metadata})
        config = self.stream.config
        if config['camera_keys'] != ['side', 'wrist']:
            raise ValueError('Expected side/wrist camera aliases')
        self.action_representation = metadata['action_representation']
        if self.action_representation not in (ABSOLUTE, POSITION_DELTA):
            raise ValueError('Unsupported ForceBench action coordinates')
        self.gripper_filter = GripperEMA(gripper_ema_alpha)
        if type(execution_steps) is not int or not 1 <= execution_steps <= metadata.get('n_action_steps', 8):
            raise ValueError('execution_steps must fit within the saved predicted action horizon')
        self.execution_steps = execution_steps
        self.action_queue = deque()
        wrench = config['wrench']
        if wrench['timestamp_unit'] != 's' or wrench['filter']['sample_hz'] != 15:
            raise ValueError('Teacher must use the saved 15 Hz, seconds-based input contract')
        self.seed = seed
        self.rollout_id = None
        self.next_step = 0
        self.patches = deque(maxlen=config['n_obs_steps'])
        self.images = LiveImagePreprocessor(image_preprocessing)
        self.lazy_visuals = True

    def needs_visual_observation(self, request):
        # Refill the full visual context before the next chunk prediction.
        # No model consumes intervening frames; wrench history remains dense.
        return (not self.lazy_visuals or request['step'] == 0
                or len(self.action_queue) < self.patches.maxlen)

    def observe(self, request, *, process_images=True):
        if request.get('contract') != POLICY_CONTRACT:
            raise ValueError('Expected canonical ForceBench request')
        if request.get('control_rate_hz') != POLICY_CONTROL_RATE_HZ:
            raise ValueError('Expected one observation per 15 Hz control step')
        value = request['observation']
        if value.get('wrench_semantics') != WRENCH_SEMANTICS or value.get('wrench_filter') != WRENCH_FILTER:
            raise ValueError('Expected raw, unfiltered parent-on-child wrist-joint wrench')
        step, rollout_id = request['step'], request['rollout_id']
        if type(step) is not int or step < 0 or not isinstance(rollout_id, str) or not rollout_id:
            raise ValueError('Invalid rollout identity or step')
        if step == 0:
            self.stream.reset()
            self.patches.clear()
            self.images.reset()
            self.gripper_filter.reset()
            self.action_queue.clear()
            self.generator = torch.Generator(device=self.device).manual_seed(self.seed)
            self.rollout_id, self.next_step = rollout_id, 0
        if rollout_id != self.rollout_id or step != self.next_step:
            raise ValueError('Teacher needs consecutive control steps; set execute_chunk=1')
        cameras = {'side': value['images']['main'], 'wrist': value['images']['wrist']}
        for image in cameras.values():
            image = np.asarray(image)
            if image.shape != (224, 224, 3) or image.dtype != np.uint8:
                raise ValueError('Expected raw RGB uint8 images of shape 224x224x3')
        cameras = self.images(cameras, decode=process_images)
        obs = self.stream.step(cameras, value['eef_wrench'], timestamp=step / 15.)
        obs = {key: tensor.to(self.device) for key, tensor in obs.items()}
        self.next_step += 1
        return obs

    def postprocess_action(self, actions, request):
        actions = absolute_tcp_actions(actions, request['observation']['state'], self.action_representation)
        return self.gripper_filter(actions)

    def buffer_actions(self, actions, request):
        # XYZ deltas share the observation anchor at prediction time, not a
        # different anchor for each later execution tick. Filter only on use.
        actions = absolute_tcp_actions(actions, request['observation']['state'], self.action_representation)
        if actions.shape != (self.execution_steps, 7) or not np.isfinite(actions).all():
            raise ValueError('Invalid predicted action chunk')
        self.action_queue.extend(actions.copy())

    def execute_next_action(self):
        return self.gripper_filter(np.asarray([self.action_queue.popleft()]))

    @torch.inference_mode()
    def infer(self, request):
        encode = self.needs_visual_observation(request)
        obs = self.observe(request, process_images=encode)
        # Encode each current camera frame once; reuse its patch tokens as the
        # preceding observation on the next control tick, as in cached training.
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == 'cuda'):
            if encode:
                current = torch.stack([obs[key][0, -1] for key in self.stream.config['camera_keys']])
                _, patches = self.teacher.obs_encoder._encode_dino(current)
                self.patches.append(patches)
                while len(self.patches) < self.patches.maxlen:
                    self.patches.append(patches)
            if not self.action_queue:
                for i, key in enumerate(self.stream.config['camera_keys']):
                    obs[key] = torch.stack([frame[i] for frame in self.patches])[None]
                predicted = self.teacher.predict_action(obs, generator=self.generator)['action']
                self.buffer_actions(predicted[0, :self.execution_steps].float().cpu().numpy(), request)
        actions = self.execute_next_action()
        if actions.shape != (1, 7) or not np.isfinite(actions).all():
            raise ValueError('Teacher returned invalid absolute TCP action')
        return dict(contract=POLICY_CONTRACT, action_space=CANONICAL_ACTION_SPACE,
                    control_rate_hz=POLICY_CONTROL_RATE_HZ, actions=actions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--dino', type=Path, help='Local copy of the frozen DINO backbone on this host')
    parser.add_argument('--policy-seed', type=int, default=42)
    parser.add_argument('--image-preprocessing', choices=('lerobot_av1', 'raw'), default='lerobot_av1')
    parser.add_argument('--gripper-ema-alpha', type=float, default=1.0, help='1 disables filtering; 0.5 is the diagnostic variant')
    parser.add_argument('--execution-steps', type=int, default=1, help='Execute consecutive predicted actions before replanning; sensors still update every tick')
    parser.add_argument('--port-file', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('high')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    metadata = copy.deepcopy(checkpoint['metadata'])
    if args.dino is not None:
        metadata['teacher_config']['policy']['dino_model_name_or_path'] = str(args.dino.resolve())
        metadata['teacher_config']['dino_model_path'] = str(args.dino.resolve())
    model = TeacherPolicy(metadata)
    model.load_state_dict(checkpoint['ema_model'], strict=True)
    teacher = model.native.to(args.device).eval().requires_grad_(False)
    teacher.noise_scheduler.register_to_config(clip_sample=False)
    identity = dict(contract=POLICY_CONTRACT, method='contact_aware_dp_teacher',
                    checkpoint=str(args.checkpoint.resolve()),
                    checkpoint_sha256=sha256(args.checkpoint),
                    checkpoint_step=checkpoint['optimizer_step'], policy_seed=args.policy_seed,
                    action_space=CANONICAL_ACTION_SPACE, control_rate_hz=15,
                    execution_steps=args.execution_steps, transport_execution_steps=1,
                    action_horizon=teacher.n_action_steps, ddim_steps=teacher.num_inference_steps,
                    observation_preprocessing=metadata['observation_preprocessing'],
                    online_image_preprocessing=image_preprocessing_config(args.image_preprocessing),
                    model_action_representation=metadata['action_representation'], gripper_ema_alpha=args.gripper_ema_alpha)
    lock = threading.Lock()

    def handler(socket):
        session = TeacherSession(teacher, metadata, args.policy_seed, args.image_preprocessing, args.gripper_ema_alpha, args.execution_steps)
        socket.send(msgpack.packb(identity))
        try:
            for data in socket:
                request = msgpack.unpackb(data, object_hook=_unpack_numpy)
                with lock:
                    response = session.infer(request)
                socket.send(msgpack.packb(response, default=_pack_numpy))
        except Exception:
            traceback.print_exc()
            raise

    with serve(handler, '127.0.0.1', 0, compression=None, max_size=None) as server:
        port = server.socket.getsockname()[1]
        args.port_file.with_suffix('.metadata.json').write_text(json.dumps(identity, indent=2) + '\n')
        args.port_file.write_text(str(port) + '\n')
        print(json.dumps(dict(state='ready', port=port, **identity)), flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
