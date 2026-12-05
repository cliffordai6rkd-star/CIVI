"""ForceBench clock, episode isolation and absolute-action adapter checks."""
import copy
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from torch import nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools/forcebench'), str(ROOT / 'third_party/forcebench')]
from teacher_server import TeacherSession
from tools.forcebench.image_preprocessing import LiveImagePreprocessor, image_preprocessing_config
from forcebench.policy_api import PolicyObservation


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(()))
        self.calls = 0

    def _encode_dino(self, images):
        self.calls += 1
        patches = images.mean((1, 2, 3))[:, None, None].expand(-1, 196, 8)
        return None, patches


class Teacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.obs_encoder = Encoder()

    def predict_action(self, obs, generator):
        self.observation = copy.deepcopy(obs)
        action = torch.tensor([.6, 0., .2, np.pi, 0., 0., 1.]).expand(1, 8, 7).clone()
        action[..., 0] += torch.rand((), generator=generator) * .001
        return {'action': action}


@pytest.fixture
def metadata():
    config = yaml.safe_load((ROOT / 'tools/forcebench/weight_sort.yaml').read_text())
    return dict(action_representation='ee_pose_rpy_absolute', observation_preprocessing=dict(
        version=1, camera_keys=['side', 'wrist'], cameras=config['cameras'],
        image=dict(color_order='rgb', flip_vertical=False), n_obs_steps=2, wrench=config['wrench']))


def request(step=0, rollout='weight_sort:seed=300', image=40):
    return PolicyObservation(step=step, rollout_id=rollout,
        state=np.array([.6, 0., .2, np.pi, 0., 0., 1.], np.float32),
        main_image=np.full((224, 224, 3), image, np.uint8),
        wrist_image=np.full((224, 224, 3), image+80, np.uint8),
        eef_wrench=np.ones(6, np.float32), prompt='Weight Sort').canonical_request()


def test_teacher_receives_consecutive_frames_and_does_not_clip_absolute_rpy(metadata):
    teacher = Teacher()
    session = TeacherSession(teacher, metadata, image_preprocessing='raw')
    first = session.infer(request())
    assert first['actions'][0, 3] > 3
    assert first['actions'].shape == (1, 7)
    session.infer(request(step=1, image=80))
    obs = teacher.observation
    torch.testing.assert_close(obs['side'][0, 0], torch.full_like(obs['side'][0, 0], 40/255))
    torch.testing.assert_close(obs['side'][0, 1], torch.full_like(obs['side'][0, 1], 80/255))
    assert obs['wrench'][0, 0, :-1].count_nonzero() == 0
    assert obs['wrench'][0, 1, :-2].count_nonzero() == 0
    assert teacher.obs_encoder.calls == 2


def test_clone_rng_history_and_same_id_episode_reset_are_isolated(metadata):
    teacher = Teacher()
    one, two = (TeacherSession(teacher, metadata, image_preprocessing='raw') for _ in range(2))
    a = one.infer(request())['actions']
    one.infer(request(step=1))
    b = two.infer(request(rollout='weight_sort:seed=301'))['actions']
    np.testing.assert_array_equal(a, b)
    repeated = one.infer(request())['actions']
    np.testing.assert_array_equal(a, repeated)
    assert one.stream.wrench.history[-2].sum() == 0


def test_eight_action_execution_keeps_every_observation_and_resets_queue(metadata):
    class ChunkTeacher(Teacher):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def predict_action(self, obs, generator):
            self.calls += 1
            self.observation = copy.deepcopy(obs)
            action = torch.tensor([.6, 0, .2, 3.14, 0, 0, 1.]).expand(1, 8, 7).clone()
            action[0, :, 0] += torch.arange(8) / 100
            return {'action': action}

    teacher = ChunkTeacher()
    session = TeacherSession(teacher, metadata, image_preprocessing='raw', execution_steps=8)
    actions = [session.infer(request(step=i, image=40+i))['actions'][0] for i in range(9)]
    np.testing.assert_allclose(np.array(actions)[:, 0], [.60,.61,.62,.63,.64,.65,.66,.67,.60])
    assert teacher.calls == 2 and teacher.obs_encoder.calls == 3
    obs = teacher.observation
    torch.testing.assert_close(obs['side'][0, 0], torch.full_like(obs['side'][0, 0], 47/255))
    torch.testing.assert_close(obs['side'][0, 1], torch.full_like(obs['side'][0, 1], 48/255))
    assert obs['wrench'][0, 1, :-9].count_nonzero() == 0
    np.testing.assert_allclose(session.infer(request())['actions'][0, 0], .60)
    assert teacher.calls == 3


def test_buffered_delta_chunk_keeps_prediction_time_anchor(metadata):
    metadata['action_representation'] = 'ee_xyz_delta_rpy_absolute'
    session = TeacherSession(Teacher(), metadata, image_preprocessing='raw', execution_steps=8)
    session.observe(request())
    actions = np.zeros((8,7), np.float32)
    actions[:,0] = .01
    session.buffer_actions(actions, request())
    first = session.execute_next_action()
    shifted = request(step=1)
    shifted['observation']['state'][0] += .1
    session.observe(shifted)
    np.testing.assert_array_equal(first, session.execute_next_action())


@pytest.mark.parametrize('method', ['dp-t', 'dp-force'])
def test_dp_full_chunk_skips_past_action_and_keeps_latest_sensor_context(metadata, monkeypatch, method):
    from tools.forcebench import matrix_server
    from diffusers import DDIMScheduler
    metadata.update(scheduler_config=dict(DDIMScheduler().config), diffusion_inference_steps=8, n_action_steps=8)
    policy = nn.Linear(1, 1)
    policy.action_start_index = 1
    contexts, encoded = [], []

    def encoder(images):
        encoded.append(images.clone())
        return images.mean((1, 2, 3))[:, None, None].expand(-1, 196, 8)

    def sample(policy, scheduler, features, generator, inference_steps, wrench):
        contexts.append((features.clone(), None if wrench is None else wrench.clone()))
        actions = torch.tensor([.6,0,.2,3.14,0,0,1.]).expand(1,9,7).clone()
        actions[0,:,0] = torch.arange(9) / 100 + .59
        return actions

    monkeypatch.setattr(matrix_server, 'sample_action', sample)
    session = matrix_server.DPSession(policy, metadata, encoder, method, 42,
                                     image_preprocessing='raw', execution_steps=8)
    actions = [session.infer(request(step=i, image=40+i))['actions'][0] for i in range(9)]
    np.testing.assert_allclose(np.array(actions)[:,0], [.60,.61,.62,.63,.64,.65,.66,.67,.60])
    assert len(contexts) == 2 and len(encoded) == 3
    features, wrench = contexts[-1]
    torch.testing.assert_close(features[0,0,0], torch.full_like(features[0,0,0], 47/255))
    torch.testing.assert_close(features[0,1,0], torch.full_like(features[0,1,0], 48/255))
    if method == 'dp-force':
        assert wrench is not None and wrench[0,1,:-9].count_nonzero() == 0
    else:
        assert wrench is None
    np.testing.assert_allclose(session.infer(request())['actions'][0,0], .60)
    assert len(contexts) == 3


def test_sparse_or_wrong_sensor_contract_is_rejected(metadata):
    session = TeacherSession(Teacher(), metadata)
    session.infer(request())
    with pytest.raises(ValueError, match='consecutive'):
        session.infer(request(step=8))
    with pytest.raises(ValueError, match='consecutive'):
        session.infer(request(step=1, rollout='other_episode'))
    value = request()
    value['observation']['wrench_filter'] = 'already_smoothed'
    with pytest.raises(ValueError, match='raw, unfiltered'):
        session.infer(value)


def test_delta_teacher_uses_latest_measured_position_and_resets_filter(metadata):
    metadata['action_representation'] = 'ee_xyz_delta_rpy_absolute'
    session = TeacherSession(Teacher(), metadata, image_preprocessing='raw', gripper_ema_alpha=.5)
    first = request()
    delta = np.array([[.01, -.02, .03, 3.14, 0, 0, -1]], np.float32)
    session.observe(first)
    result = session.postprocess_action(delta, first)
    np.testing.assert_allclose(result[0, :3], first['observation']['state'][:3] + delta[0, :3])
    second = request(step=1)
    second['observation']['state'][0] += .1
    session.observe(second)
    delta[0, 6] = 1
    result = session.postprocess_action(delta, second)
    assert result[0, 6] == 0
    np.testing.assert_allclose(result[0, 0], second['observation']['state'][0] + .01)
    session.observe(request())
    assert session.postprocess_action(delta, first)[0, 6] == 1


def test_av1_is_applied_before_encoder_and_preserves_wrench_and_episode_isolation(metadata):
    teacher, reference = Teacher(), Teacher()
    live = TeacherSession(teacher, metadata)
    decoded = TeacherSession(reference, metadata, image_preprocessing='raw')
    codec = LiveImagePreprocessor()
    rng = np.random.default_rng(61)
    first = None
    for step in range(4):
        raw = request(step=step)
        for key in ('main', 'wrist'):
            raw['observation']['images'][key] = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
        if step == 0:
            first = copy.deepcopy(raw)
        processed = copy.deepcopy(raw)
        processed['observation']['images'] = codec(raw['observation']['images'])
        assert not np.array_equal(processed['observation']['images']['main'], raw['observation']['images']['main'])
        a = live.infer(raw)['actions']
        b = decoded.infer(processed)['actions']
        np.testing.assert_array_equal(a, b)
        for key in teacher.observation:
            torch.testing.assert_close(teacher.observation[key], reference.observation[key], rtol=0, atol=0)
    # Step zero clears both codec and sensor history, including with reused IDs.
    live.infer(first)
    restarted = copy.deepcopy(teacher.observation)
    TeacherSession(teacher, metadata).infer(first)
    for key in restarted:
        torch.testing.assert_close(restarted[key], teacher.observation[key], rtol=0, atol=0)
    assert image_preprocessing_config()['fps'] == 15


def test_av1_uses_only_current_and_previous_keyframe_without_buffer_aliasing():
    codec = LiveImagePreprocessor()
    pairs = []
    def record(first, second, index):
        pairs.append((int(first[0, 0, 0]), int(second[0, 0, 0]), index))
        return second.copy()
    codec._roundtrip = record
    frame = np.full((224, 224, 3), 10, np.uint8)
    codec({'side': frame})
    frame.fill(20)
    codec({'side': frame})
    frame.fill(30)
    codec({'side': frame})
    codec.reset()
    frame.fill(40)
    codec({'side': frame})
    assert pairs == [(10, 10, 0), (10, 20, 1), (30, 30, 0), (40, 40, 0)]


def test_lazy_av1_matches_eager_pixels_across_skipped_gops_and_reset():
    eager, lazy = LiveImagePreprocessor(), LiveImagePreprocessor()
    rng = np.random.default_rng(61)
    for count in (18, 5):
        eager.reset(); lazy.reset()
        for step in range(count):
            frames = {key: rng.integers(0, 256, (224,224,3), dtype=np.uint8)
                      for key in ('side', 'wrist')}
            needed = step == 0 or step % 8 in (7, 0)
            expected, actual = eager(frames), lazy(frames, decode=needed)
            if needed:
                for key in frames:
                    np.testing.assert_array_equal(actual[key], expected[key])
            for frame in frames.values():
                frame.fill(0)  # Producer may reuse its input buffers.


@pytest.mark.parametrize('execution_steps', [1, 3, 8])
@pytest.mark.parametrize('method', ['teacher', 'dp-t', 'dp-force'])
def test_lazy_visuals_preserve_actions_rng_and_dense_sensor_context(metadata, monkeypatch, execution_steps, method):
    from tools.forcebench import matrix_server
    from diffusers import DDIMScheduler
    metadata.update(scheduler_config=dict(DDIMScheduler().config), diffusion_inference_steps=8, n_action_steps=8)
    contexts = [[], []]
    if method == 'teacher':
        class CapturingTeacher(Teacher):
            def __init__(self, records):
                super().__init__(); self.records = records
            def predict_action(self, obs, generator):
                self.records.append(copy.deepcopy(obs))
                return super().predict_action(obs, generator)
        sessions = [TeacherSession(CapturingTeacher(records), metadata,
                    image_preprocessing='raw', execution_steps=execution_steps)
                    for records in contexts]
    else:
        policies = [nn.Linear(1,1), nn.Linear(1,1)]
        for i, policy in enumerate(policies):
            policy.action_start_index = 1; policy.index = i
        def sample(policy, scheduler, features, generator, inference_steps, wrench):
            contexts[policy.index].append(dict(features=features.clone(),
                wrench=wrench.clone() if wrench is not None else torch.zeros(1)))
            action = torch.zeros(1,9,7)
            action += torch.rand((), generator=generator) + features.float().mean()
            return action
        monkeypatch.setattr(matrix_server, 'sample_action', sample)
        def encoder(images):
            return images.mean((1,2,3))[:,None,None].expand(-1,196,8)
        sessions = [matrix_server.DPSession(policy, metadata, encoder, method, 42,
                    image_preprocessing='raw', execution_steps=execution_steps) for policy in policies]
    sessions[0].lazy_visuals = False
    for count in (execution_steps * 2 + 2, 3):
        for step in range(count):
            value = request(step=step, image=40+step)
            value['observation']['eef_wrench'] *= step + 1
            a, b = [session.infer(copy.deepcopy(value)) for session in sessions]
            np.testing.assert_array_equal(a['actions'], b['actions'])
    assert len(contexts[0]) == len(contexts[1])
    for eager, lazy in zip(*contexts):
        for key in eager:
            torch.testing.assert_close(eager[key], lazy[key], rtol=0, atol=0)


def test_pi0_rgb_lazy_codec_preserves_consumed_pixels_and_wrench(metadata):
    from tools.forcebench.matrix_server import RGBSession
    eager, lazy = [RGBSession(nn.Linear(1,1), metadata, None) for _ in range(2)]
    eager.lazy_visuals = False
    for count in (12, 3):
        for step in range(count):
            value = request(step=step, image=40+step)
            value['render_images'] = step % 5 == 0
            a, b = eager.infer(value), lazy.infer(value)
            if value['render_images']:
                for key in a['images']:
                    np.testing.assert_array_equal(a['images'][key], b['images'][key])
            else:
                assert a == b
            np.testing.assert_array_equal(eager.stream.wrench.history, lazy.stream.wrench.history)
