"""Visualize saved actions or a bounded live-teacher diagnostic on the same scenes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'third_party/forcebench')]
import av
import msgpack
import numpy as np
from PIL import Image, ImageDraw
from websockets.sync.server import serve
from forcebench.policy_api import CANONICAL_ACTION_SPACE, POLICY_CONTRACT
from forcebench.policy_transport import _pack_numpy, _unpack_numpy
from tools.forcebench.action_processing import GripperEMA, binary_gripper_actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='Saved batch directory, retaining clone order')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--gui', action='store_true', help='Open Isaac Sim on the current desktop; keep the final scene open until the window is closed')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--preserve-last-gripper', action='store_true', help='Diagnostic final-settle intervention only')
    parser.add_argument('--legacy-measured-settle', action='store_true', help='Reproduce the old measured-opening settle bug')
    parser.add_argument('--gripper-ema-alpha', type=float, default=1.0)
    parser.add_argument('--binary-gripper', action='store_true', help='Diagnostic intervention: threshold the physical gripper command at zero')
    parser.add_argument('--live-teacher', type=Path, help='Use live predictions instead of saved actions')
    parser.add_argument('--dino', type=Path, default=ROOT/'model/model/dinov3-vitb16-pretrain-lvd1689m')
    args = parser.parse_args()
    if args.preserve_last_gripper and args.legacy_measured_settle:
        parser.error('Choose at most one gripper-settle override')
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=False)
    sources = sorted(args.source.resolve().glob('seed_*/rollout.npz'))
    if not sources:
        raise ValueError('No saved rollouts')
    source_summaries = [json.loads(path.with_name('summary.json').read_text()) for path in sources]
    source_profile = source_summaries[0]['arm_controller_profile']
    source_settle = source_summaries[0].get('gripper_hold_mode', 'last_policy_command')
    settle_frames = source_summaries[0].get('final_settle_frames', 8)
    for summary in source_summaries:
        if summary['arm_controller_profile'] != source_profile:
            raise ValueError('Source rollouts use different arm controllers')
        if summary.get('gripper_hold_mode', 'last_policy_command') != source_settle or summary.get('final_settle_frames', 8) != settle_frames:
            raise ValueError('Source rollouts use different final-settle settings')
    gripper_hold_mode = ('measured_state' if args.legacy_measured_settle else
                         'last_policy_command' if args.preserve_last_gripper else source_settle)
    traces = {int(path.parent.name.split('_')[1]): dict(np.load(path)) for path in sources}
    seeds = list(traces)
    filters = {seed: GripperEMA(args.gripper_ema_alpha) for seed in seeds}
    sessions = {}
    policy_lock = threading.Lock()
    if args.live_teacher:
        import torch
        from tools.forcebench.matrix_server import load_teacher
        from tools.forcebench.teacher_server import TeacherSession
        torch.set_num_threads(2)
        torch.set_float32_matmul_precision('high')
        teacher, metadata = load_teacher(args.live_teacher, args.dino, args.device)
        teacher.noise_scheduler.register_to_config(clip_sample=False)
        sessions = {seed: TeacherSession(teacher, metadata, seed=42) for seed in seeds}
    predicted, executed = {seed: [] for seed in seeds}, {seed: [] for seed in seeds}
    frames, outputs, streams, states, wrenches = {}, {}, {}, {}, {}
    for seed in seeds:
        frames[seed], states[seed], wrenches[seed] = 0, [], []
        outputs[seed] = av.open(str(out / f'seed_{seed:03d}.mp4'), 'w')
        stream = outputs[seed].add_stream('libx264', rate=15)
        stream.width, stream.height, stream.pix_fmt = 448, 264, 'yuv420p'
        stream.options = {'crf': '20', 'preset': 'fast'}
        streams[seed] = stream

    def handler(socket):
        socket.send(msgpack.packb(dict(name='live_teacher_probe' if sessions else 'saved_action_reconstruction', learned_policy=bool(sessions))))
        for packet in socket:
            request = msgpack.unpackb(packet, object_hook=_unpack_numpy)
            seed = int(request['rollout_id'].rsplit('=', 1)[1]); step = request['step']
            if step != frames[seed]:
                raise ValueError('Nonconsecutive observation')
            obs = request['observation']; trace = traces[seed]
            if sessions:
                with policy_lock:
                    raw_action = sessions[seed].infer(request)['actions'][0]
            else:
                raw_action = trace['actions'][min(step, len(trace['actions']) - 1)]
            action = filters[seed](raw_action[None])[0]
            if args.binary_gripper:
                action = binary_gripper_actions(action)
            predicted[seed].append(raw_action.copy()); executed[seed].append(action.copy())
            states[seed].append(obs['state'].copy()); wrenches[seed].append(obs['eef_wrench'].copy())
            canvas = Image.new('RGB', (448, 264))
            canvas.paste(Image.fromarray(obs['images']['main']), (0, 40))
            canvas.paste(Image.fromarray(obs['images']['wrist']), (224, 40))
            draw = ImageDraw.Draw(canvas)
            label = 'Live teacher probe' if sessions else 'Reconstructed saved actions'
            draw.text((5, 3), f'{label} | scene {seed} | step {step}', fill='white')
            draw.text((5, 20), f'grip cmd {action[6]:+.3f}   measured {obs["state"][6]:+.3f}   (-1 close, +1 open)', fill='white')
            outputs[seed].mux(streams[seed].encode(av.VideoFrame.from_ndarray(np.asarray(canvas), format='rgb24')))
            frames[seed] += 1
            socket.send(msgpack.packb(dict(contract=POLICY_CONTRACT, action_space=CANONICAL_ACTION_SPACE,
                                          control_rate_hz=15., actions=action[None]), default=_pack_numpy))

    evaluator = ROOT / 'third_party/forcebench/scripts/evaluation/inference_forcebench_vectorized.py'
    original = evaluator.read_text()
    # Replaying an intervention with default gains changes the trajectory.
    profile_fields = {
        'actuator_stiffness': 'servo_arm_stiffness', 'actuator_damping': 'servo_arm_damping',
        'dls_damping': 'smooth_ik_dls_damping', 'max_position_error_m': 'smooth_ik_max_position_error_m',
        'max_rotation_error_rad': 'smooth_ik_max_rotation_error_rad', 'max_joint_step_rad': 'smooth_ik_max_joint_step_rad',
        'max_velocity_rad_s': 'servo_max_velocity_rad_s', 'max_acceleration_rad_s2': 'servo_max_acceleration_rad_s2',
        'max_jerk_rad_s3': 'servo_max_jerk_rad_s3', 'min_duration_s': 'servo_min_duration_s',
        'constraint_samples': 'servo_constraint_samples',
    }
    marker = 'cfg = ForceBenchEnvCfg()'
    assert original.count(marker) == 1
    overrides = '\n'.join(f'cfg.{field} = {source_profile[key]!r}' for key, field in profile_fields.items())
    original = original.replace(marker, marker + '\n' + overrides)
    before = '    settle_states = as_numpy(env.policy_state)'
    assert original.count(before) == 1
    original = original.replace(before, '''    settle_audit = dict(
        before_reports=[evaluate_one(task, env, i) for i in range(args.num_envs)],
        before_wrench=as_numpy(env.force_sensor_joint_raw).tolist(),
        last_policy_gripper_open_fraction=grippers.tolist())
''' + before)
    after = '    final_states = as_numpy(env.policy_state)'
    assert original.count(after) == 1
    original = original.replace(after, after + '''
    settle_audit.update(after_reports=final_reports,
        after_wrench=as_numpy(env.force_sensor_joint_raw).tolist(),
        settle_gripper_open_fraction=settle_grippers.tolist())
    (args.output_dir / 'settle_audit.json').write_text(json.dumps(settle_audit, indent=2))
''')
    if args.gui:
        marker = '    env.close()\n'
        assert original.count(marker) == 1
        original = original.replace(marker, '''    if aggregate_path.is_file():
        print('Replay finished. Close the Isaac Sim window to exit.', flush=True)
        while simulation_app.is_running():
            env.sim.render()
''' + marker)
    evaluator = out / 'diagnostic_evaluator.py'
    evaluator.write_text(original)
    report = dict(scope='bounded live-teacher diagnostic, not the full benchmark' if sessions else 'saved-action reconstruction, not a learned-policy score',
                  sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                  teacher=str(args.live_teacher) if args.live_teacher else None, policy_seed=42 if sessions else None,
                  preserve_last_gripper=gripper_hold_mode == 'last_policy_command',
                  gripper_hold_mode=gripper_hold_mode, final_settle_frames=settle_frames,
                  source_arm_controller_profile=source_profile, gui=args.gui,
                  gripper_command_mode='binary' if args.binary_gripper else 'continuous',
                  gripper_binary_threshold=0.0 if args.binary_gripper else None,
                  gripper_ema_alpha=args.gripper_ema_alpha, seeds=seeds)
    with serve(handler, '127.0.0.1', 0, compression=None, max_size=None) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        port = server.socket.getsockname()[1]
        command = ['bash', str(ROOT/'tools/forcebench/sim.sh'), str(evaluator), '--task', 'weight_sort',
                   '--seeds', ','.join(map(str,seeds)), '--num_envs', str(len(seeds)), '--env_spacing', '6',
                   '--policy_host', '127.0.0.1', '--policy_port', str(port), '--policy_adapter', 'forcebench_ws',
                   '--execute_chunk', '1', '--max_steps', str(args.steps), '--save_images', '--save_rollouts',
                   '--output_dir', str(out/'simulation'), '--enable_cameras', '--device', args.device,
                   '--gripper_hold_mode', gripper_hold_mode, '--final_settle_frames', str(settle_frames)]
        if not args.gui:
            command.append('--headless')
        try:
            with (out/'simulation.log').open('w') as log:
                subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                               timeout=None if args.gui else 1800,
                               env=dict(os.environ, FORCEBENCH_GUI='1' if args.gui else '0', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1'))
        finally:
            server.shutdown()
            report['reconstruction'] = {}
            for seed in seeds:
                outputs[seed].mux(streams[seed].encode()); outputs[seed].close()
                if states[seed]:
                    measured = np.stack(states[seed]); count = min(len(measured),len(traces[seed]['states']))
                    error = measured[:count] - traces[seed]['states'][:count]
                    report['reconstruction'][str(seed)] = dict(frames=len(measured),
                        tcp_vector_rmse_m=float(np.sqrt(np.mean(np.sum(error[:,:3]**2,axis=1)))),
                        gripper_max_abs_difference=float(np.max(np.abs(error[:,6]))))
                    np.savez_compressed(out/f'seed_{seed:03d}_observations.npz', states=measured, wrenches=np.stack(wrenches[seed]),
                                        predicted_actions=np.stack(predicted[seed]), filtered_actions=np.stack(executed[seed]))
            (out/'replay_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
