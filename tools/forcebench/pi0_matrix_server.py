"""One pi0 rollout session per socket; causal RGB processing on every tick."""
import argparse
from collections import deque
import importlib.util
import json
from pathlib import Path
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'third_party/forcebench')]
import msgpack
import numpy as np
from websockets.sync.client import connect
from websockets.sync.server import serve
from forcebench.policy_api import POLICY_CONTRACT, CANONICAL_ACTION_SPACE
from forcebench.policy_transport import _pack_numpy, _unpack_numpy
from tools.forcebench.action_processing import GripperEMA, binary_gripper_actions


def absolute_actions(value):
    actions = np.asarray(value, dtype=np.float32)
    if actions.shape != (50, 7) or not np.isfinite(actions).all():
        raise ValueError('Expected 50 finite absolute XYZ/RPY/gripper actions')
    # XYZ/RPY are physical units. The simulator owns workspace/gripper bounds.
    return actions


class Pi0Session:
    def __init__(self, policy, processor, key_factory, seed, replan=5, gripper_ema_alpha=1.0,
                 binary_gripper=False):
        if type(replan) is not int or not 1 <= replan <= 50:
            raise ValueError('pi0 execution steps must be in [1,50]')
        self.policy, self.processor, self.key_factory = policy, processor, key_factory
        self.seed, self.replan = seed, replan
        self.actions = deque()
        self.gripper_filter = GripperEMA(gripper_ema_alpha)
        self.binary_gripper = binary_gripper
        self.next_step, self.rollout = 0, None

    def infer(self, request):
        if request['step'] == 0:
            self.actions.clear()
            self.gripper_filter.reset()
            self.rng = self.key_factory(self.seed)
            self.next_step, self.rollout = 0, request['rollout_id']
        if request['step'] != self.next_step or request['rollout_id'] != self.rollout:
            raise ValueError('pi0 adapter needs consecutive control ticks')
        # Even when reusing actions, ingest RGB and wrench at the training rate.
        processed = self.processor(dict(request, render_images=not self.actions))
        if not self.actions:
            self.policy._rng = self.rng
            result = self.policy.infer({
                'observation/state': np.asarray(request['observation']['state'], np.float32),
                'observation/image': processed['images']['main'],
                'observation/wrist_image': processed['images']['wrist']})
            self.rng = self.policy._rng
            self.actions.extend(absolute_actions(result['actions'])[:self.replan])
        self.next_step += 1
        actions = self.gripper_filter(np.asarray([self.actions.popleft()]))
        if self.binary_gripper:
            actions = binary_gripper_actions(actions)
        return dict(contract=POLICY_CONTRACT, action_space=CANONICAL_ACTION_SPACE,
                    control_rate_hz=15., actions=actions)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--training-dir', type=Path, required=True)
    p.add_argument('--checkpoint-step', type=int, default=20000)
    p.add_argument('--rgb-port', type=int, required=True)
    p.add_argument('--policy-seed', type=int, required=True)
    p.add_argument('--gripper-ema-alpha', type=float, default=1.0)
    p.add_argument('--binary-gripper', action='store_true', help='After denormalization and optional EMA, map g>=0 to +1 (open), g<0 to -1 (close)')
    p.add_argument('--execution-steps', type=int, choices=range(1,51), default=5)
    p.add_argument('--port-file', type=Path, required=True)
    args = p.parse_args()
    spec = importlib.util.spec_from_file_location('weight_sort_training', args.training_dir/'train_weight_sort_pi0.py')
    training = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = training
    spec.loader.exec_module(training)
    import jax
    from openpi.policies.policy_config import create_trained_policy
    cfg = training.make_config()
    checkpoint = cfg.checkpoint_dir/str(args.checkpoint_step)
    if args.checkpoint_step < 1 or not checkpoint.is_dir():
        raise ValueError(f'Missing requested pi0 checkpoint: {checkpoint}')
    prompt = json.loads((args.training_dir/'protocol.json').read_text())['prompt']
    policy = create_trained_policy(cfg, checkpoint, default_prompt=prompt, sample_kwargs={'num_steps':10})
    identity = dict(method=args.training_dir.name, checkpoint=str(checkpoint), checkpoint_step=args.checkpoint_step,
                    policy_seed=args.policy_seed, action_space=CANONICAL_ACTION_SPACE,
                    action_horizon=50, execution_steps=args.execution_steps, transport_execution_steps=1,
                    sampling_steps=10, control_rate_hz=15., gripper_ema_alpha=args.gripper_ema_alpha,
                    gripper_command_mode='binary' if args.binary_gripper else 'continuous',
                    gripper_binary_threshold=0.0 if args.binary_gripper else None)
    lock = threading.Lock()
    def handler(socket):
        with connect(f'ws://127.0.0.1:{args.rgb_port}', compression=None, max_size=None) as rgb:
            rgb.recv()
            def process(request):
                rgb.send(msgpack.packb(request, default=_pack_numpy))
                return msgpack.unpackb(rgb.recv(), object_hook=_unpack_numpy)
            session = Pi0Session(policy, process, jax.random.key, args.policy_seed,
                                 replan=args.execution_steps, gripper_ema_alpha=args.gripper_ema_alpha,
                                 binary_gripper=args.binary_gripper)
            socket.send(msgpack.packb(identity))
            for packet in socket:
                request = msgpack.unpackb(packet, object_hook=_unpack_numpy)
                with lock:
                    response = session.infer(request)
                socket.send(msgpack.packb(response, default=_pack_numpy))
    with serve(handler, '127.0.0.1', 0, compression=None, max_size=None) as server:
        args.port_file.with_suffix('.metadata.json').write_text(json.dumps(identity, indent=2)+'\n')
        args.port_file.write_text(str(server.socket.getsockname()[1])+'\n')
        print(json.dumps(dict(state='ready', **identity)), flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
