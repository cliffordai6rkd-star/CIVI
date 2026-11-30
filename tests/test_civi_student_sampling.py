"""Episode resets reproduce a continuous, isolated diffusion noise stream."""
from pathlib import Path
from types import SimpleNamespace
import sys

import torch
from diffusers import DDIMScheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party/libero90"))
from inference.civi_student import OnlinePipeline
from inference.civi_student_models import predict


def test_episode_sampling_advances_repeats_and_does_not_overlap_adjacent_seeds():
    inputs = []

    def denoise(action, timestep, context):
        inputs.append(action.clone())
        return torch.zeros_like(action)

    policy = SimpleNamespace(horizon=16, context=lambda patches: patches,
                             model=denoise, action_scale=1., action_offset=0.)
    scheduler = DDIMScheduler(num_train_timesteps=100, clip_sample=False)
    pipeline = OnlinePipeline.__new__(OnlinePipeline)
    pipeline.device = torch.device("cpu")
    pipeline.filter = SimpleNamespace(reset=lambda: None)
    patches = torch.zeros(1, 2, 2, 196, 1)

    def episode(seed):
        pipeline.reset(seed)
        inputs.clear()
        actions = []
        for _ in range(3):
            # Unrelated global sampling must not perturb the policy generator.
            torch.randn(31)
            actions.append(predict(policy, scheduler, patches, 1, generator=pipeline.generator))
        return torch.stack(inputs), torch.stack(actions)

    noise, actions = episode(130000)
    reference = torch.Generator().manual_seed(130000)
    expected = torch.stack([torch.randn(1, 16, 7, generator=reference) for _ in range(3)])
    torch.testing.assert_close(noise, expected, rtol=0, atol=0)
    assert not torch.equal(noise[0], noise[1])
    other_noise, other_actions = episode(130001)
    assert not torch.equal(noise[1], other_noise[0])
    assert not torch.equal(actions, other_actions)
    repeated_noise, repeated_actions = episode(130000)
    torch.testing.assert_close(noise, repeated_noise, rtol=0, atol=0)
    torch.testing.assert_close(actions, repeated_actions, rtol=0, atol=0)
