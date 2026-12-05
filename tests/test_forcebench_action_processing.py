import copy

import numpy as np
import torch

from diffusion_policy.model.common.normalizer import SingleFieldLinearNormalizer
from diffusion_policy.training.policy_models import checkpoint_metadata
from tools.forcebench.action_processing import ABSOLUTE, POSITION_DELTA, GripperEMA, absolute_tcp_actions
from tools.forcebench.prepare_position_delta_teacher import convert


def test_gripper_filter_is_causal_resets_and_does_not_change_tcp():
    actions = np.tile([.5, .1, .2, 3.14, 0, 0, 1.], (6, 1)).astype(np.float32)
    actions[:, 6] = [1, -1, 1, -1, -1, -1]
    np.testing.assert_array_equal(GripperEMA()(actions), actions)
    filt = GripperEMA(.5)
    result = np.concatenate([filt(row[None]) for row in actions])
    np.testing.assert_array_equal(result[:, :6], actions[:, :6])
    np.testing.assert_allclose(result[:, 6], [1, 0, .5, -.25, -.625, -.8125])
    filt.reset()
    assert filt(actions[:1])[0, 6] == 1


def test_delta_supervision_uses_current_state_and_training_only_normalizer():
    states = torch.tensor([[.4, 0, .1], [.5, 0, .2], [.6, 0, .3], [.7, 0, .4]])
    actions = torch.arange(3 * 3 * 7, dtype=torch.float32).reshape(3, 3, 7) / 100
    norm = SingleFieldLinearNormalizer.create_fit(actions[:2].reshape(-1, 7), mode='gaussian')
    metadata = dict(action=actions, windows=torch.tensor([[0, 1], [1, 2], [2, 3]]),
        train=torch.tensor([0, 1]), action_valid=torch.ones(3, 3, dtype=torch.bool),
        normalizer_state={'params_dict.action.' + k.removeprefix('params_dict.'): v.clone() for k, v in norm.state_dict().items()},
        action_scale=norm.params_dict['scale'].detach().clone(), action_offset=norm.params_dict['offset'].detach().clone(),
        teacher_config={'policy': {'action_representation': ABSOLUTE}})
    result, error = convert(metadata, states)
    assert error < 1e-6
    torch.testing.assert_close(result['action'][0, :, :3], actions[0, :, :3] - states[1])
    torch.testing.assert_close(result['action'][..., 3:], actions[..., 3:])
    for key, value in metadata['normalizer_state'].items():
        torch.testing.assert_close(result['normalizer_state'][key][3:], value[3:])
    changed = copy.deepcopy(metadata)
    changed['action'][2] += 100
    other, _ = convert(changed, states)
    torch.testing.assert_close(other['action_scale'], result['action_scale'])
    torch.testing.assert_close(other['action_offset'], result['action_offset'])
    anchor = np.r_[states[1].numpy(), [0, 0, 0, 1]]
    np.testing.assert_allclose(absolute_tcp_actions(result['action'][0].numpy(), anchor, POSITION_DELTA), actions[0].numpy(), atol=1e-7)
    assert checkpoint_metadata(result)['action_transform'] == result['action_transform']
