"""Explicit action coordinates and optional per-rollout gripper smoothing."""
import numpy as np

ABSOLUTE = 'ee_pose_rpy_absolute'
POSITION_DELTA = 'ee_xyz_delta_rpy_absolute'


def binary_gripper_actions(actions):
    """Threshold physical gripper commands at zero; preserve XYZ/RPY verbatim."""
    result = np.asarray(actions, dtype=np.float32).copy()
    result[..., 6] = np.where(result[..., 6] >= 0, 1.0, -1.0)
    return result


def absolute_tcp_actions(actions, state, representation):
    result = np.asarray(actions, dtype=np.float32).copy()
    if representation == POSITION_DELTA:
        anchor = np.asarray(state, dtype=np.float32)
        if anchor.shape != (7,) or not np.isfinite(anchor).all():
            raise ValueError('Position deltas require the current measured seven-dimensional TCP state')
        result[..., :3] += anchor[:3]
    elif representation != ABSOLUTE:
        raise ValueError(f'Unsupported ForceBench action representation: {representation}')
    return result


class GripperEMA:
    def __init__(self, alpha=1.0):
        if not 0 < alpha <= 1:
            raise ValueError('Gripper EMA alpha must be in (0, 1]')
        self.alpha = float(alpha)
        self.reset()

    def reset(self):
        self.previous = None

    def __call__(self, actions):
        result = np.asarray(actions, dtype=np.float32).copy()
        if self.alpha == 1:
            return result
        for row in result.reshape(-1, 7):
            command = float(np.clip(row[6], -1, 1))
            self.previous = command if self.previous is None else self.alpha * command + (1-self.alpha) * self.previous
            row[6] = self.previous
        return result
