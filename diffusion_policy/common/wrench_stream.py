"""The same episode-local sensor processing for HDF5 loading and live inference."""
from collections import deque
import copy
import math
import numpy as np
import torch
from .wrench_filter import CausalWrenchFilter


class WrenchObservationStream:
    """Accept one measured, time-aligned six-axis wrench per observation.

    Output remains in physical units. The policy's saved normalizer is applied
    later, exactly once. Call reset at every episode boundary.
    """

    def __init__(self, config):
        self.config = copy.deepcopy(config)
        if config.get('version') != 1:
            raise ValueError('Unsupported wrench stream version')
        self.history_steps = int(config['history_steps'])
        if self.history_steps != 20:
            raise ValueError('The current response/renderer architecture requires 20 wrench samples')
        self.scale = np.asarray(config.get('scale', [1.] * 6), dtype=np.float64)
        self.bias = np.asarray(config.get('bias', [0.] * 6), dtype=np.float64)
        if self.scale.shape != (6,) or self.bias.shape != (6,) or not np.isfinite([self.scale, self.bias]).all():
            raise ValueError('Wrench scale/bias must contain six finite physical-unit conversions')
        self.columns = list(config.get('columns', range(6)))
        if len(self.columns) != 6 or len(set(self.columns)) != 6 or min(self.columns) < 0:
            raise ValueError('Select six distinct wrench columns in Fx,Fy,Fz,Tx,Ty,Tz order')
        f = config['filter']
        self.time_mode = f['time_mode']
        if self.time_mode not in ('timestamps', 'fixed_rate'):
            raise ValueError('time_mode must be timestamps or fixed_rate')
        self.time_scale = {'s': 1., 'ms': 1e-3, 'us': 1e-6, 'ns': 1e-9}[config['timestamp_unit']]
        self.filter = CausalWrenchFilter(float(f['cutoff_hz']), float(f['sample_hz']))
        self.contact_config = config['contact']
        c = self.contact_config
        if not (math.isfinite(c['free_threshold']) and math.isfinite(c['contact_threshold'])
                and 0 <= c['free_threshold'] <= c['contact_threshold']):
            raise ValueError('Contact thresholds must be finite and 0 <= free <= contact')
        if min(c['enter_frames'], c['exit_frames']) < 1:
            raise ValueError('Contact debounce lengths must be positive')
        self.reset()

    @classmethod
    def from_checkpoint(cls, checkpoint):
        if not isinstance(checkpoint, dict):
            checkpoint = torch.load(checkpoint, map_location='cpu', weights_only=True)
        metadata = checkpoint.get('metadata', checkpoint)
        return cls(metadata['observation_preprocessing']['wrench'])

    def reset(self):
        self.filter.reset()
        self.previous_timestamp = None
        self.history = deque([np.zeros(6, np.float32) for _ in range(self.history_steps)], maxlen=self.history_steps)
        self.contact = False
        self.above = self.below = 0

    def step(self, raw_wrench, timestamp=None):
        value = np.asarray(raw_wrench)
        if value.ndim != 1 or len(value) <= max(self.columns):
            raise ValueError('Measured wrench does not contain the configured six columns')
        dt = None
        if self.time_mode == 'timestamps':
            if timestamp is None or not np.isfinite(timestamp):
                raise ValueError('A finite source timestamp is required by the checkpoint')
            timestamp = np.asarray(timestamp).item()
            if self.previous_timestamp is not None:
                # Subtract integer clocks BEFORE converting to floating seconds.
                dt = (timestamp - self.previous_timestamp) * self.time_scale
                if dt <= 0:
                    raise ValueError('Wrench timestamps must increase within an episode')
            self.previous_timestamp = timestamp
        physical = value[self.columns].astype(np.float64) * self.scale - self.bias
        filtered = self.filter(physical, dt=dt) if self.config['filter']['enabled'] else physical.astype(np.float32)
        if not np.isfinite(filtered).all():
            raise ValueError('Wrench must be finite')
        self.history.append(filtered)
        magnitude = float(np.linalg.norm(filtered[:3]))
        c = self.contact_config
        self.above = self.above + 1 if magnitude > c['contact_threshold'] else 0
        self.below = self.below + 1 if magnitude < c['free_threshold'] else 0
        if not self.contact and self.above >= c['enter_frames']:
            self.contact, self.above = True, 0
        if self.contact and self.below >= c['exit_frames']:
            self.contact, self.below = False, 0
        return np.stack(self.history), 2 * int(self.contact)
