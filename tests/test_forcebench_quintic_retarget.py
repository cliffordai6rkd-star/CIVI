"""Retargeting must preserve valid initial derivatives above the search margin."""
import importlib.util
from pathlib import Path
import sys

import torch


def load_control():
    path = Path(__file__).resolve().parents[1] / 'third_party/forcebench/forcebench/control.py'
    spec = importlib.util.spec_from_file_location('forcebench_control_test', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_valid_acceleration_above_margin_can_be_retargeted_continuously():
    module = load_control()
    trajectory = module.SynchronizedQuinticTrajectory()
    trajectory.reset(torch.zeros(1, 1))
    trajectory.velocity[:] = 0.03451704978942871
    trajectory.acceleration[:] = 19.208715438842773
    before = [x.clone() for x in trajectory._require_state()]
    target = torch.tensor([[0.05]])
    assert trajectory.plan(target)
    samples = torch.linspace(0., trajectory.duration_s, 4097)
    position, velocity, acceleration, jerk = trajectory._evaluate(trajectory._coefficients, samples)
    for got, expected in zip((position[0], velocity[0], acceleration[0]), before):
        torch.testing.assert_close(got, expected)
    assert velocity.abs().max() <= trajectory.limits.max_velocity_rad_s + 1e-5
    assert acceleration.abs().max() <= trajectory.limits.max_acceleration_rad_s2 + 1e-5
    assert jerk.abs().max() <= trajectory.limits.max_jerk_rad_s3 + 1e-3
    torch.testing.assert_close(trajectory.step(trajectory.duration_s), target)
    assert torch.count_nonzero(trajectory.velocity) == 0
    assert torch.count_nonzero(trajectory.acceleration) == 0


def test_rest_to_rest_planning_keeps_original_duration_search():
    module = load_control()
    trajectory = module.SynchronizedQuinticTrajectory()
    trajectory.reset(torch.zeros(1, 7))
    target = torch.tensor([[.08, -.06, .04, -.03, .02, -.01, 0.]])
    duration = trajectory._initial_duration(target, trajectory.limits.min_duration_s)
    for _ in range(trajectory._MAX_DURATION_ITERATIONS):
        coefficients = trajectory._make_coefficients(target, duration)
        scale = trajectory._constraint_scale(coefficients, duration)
        if scale <= trajectory._CONSTRAINT_MARGIN:
            break
        duration *= max(1.05, 1.02 * scale / trajectory._CONSTRAINT_MARGIN)
    assert trajectory.plan(target)
    assert trajectory.duration_s == duration
    torch.testing.assert_close(trajectory._coefficients, coefficients, rtol=0., atol=0.)
