"""Restore the two-camera observation adapter from a training checkpoint."""
from collections import deque
import copy
import torch
from .wrench_stream import WrenchObservationStream
from diffusion_policy.dataset.hdf5_dataset import image_tensor


class CheckpointObservationStream:
    """Produce policy observations from RAW images/wrench; do not filter upstream.

    Camera dictionaries use the canonical camera_keys saved in the checkpoint.
    Timestamp values retain the saved unit, including integer nanosecond clocks.
    Wrench outputs remain physical, for the policy's saved normalizer to handle.
    """

    def __init__(self, checkpoint):
        if not isinstance(checkpoint, dict):
            checkpoint=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.config=copy.deepcopy(checkpoint['metadata']['observation_preprocessing'])
        self.wrench=WrenchObservationStream(self.config['wrench'])
        self.reset()

    def reset(self):
        self.wrench.reset()
        self.observations=deque(maxlen=self.config['n_obs_steps'])

    def step(self, cameras, raw_wrench, timestamp=None):
        history,phase=self.wrench.step(raw_wrench,timestamp)
        settings=self.config['image']
        rgb={key:image_tensor(cameras[key],color_order=settings['color_order'],
                             flip_vertical=settings['flip_vertical']).float()/255
             for key in self.config['camera_keys']}
        self.observations.append((rgb,torch.from_numpy(history),phase))
        while len(self.observations)<self.config['n_obs_steps']:
            self.observations.append(self.observations[0])
        result={key:torch.stack([row[0][key] for row in self.observations])[None]
                for key in self.config['camera_keys']}
        result['wrench']=torch.stack([row[1] for row in self.observations])[None]
        result['contact_phase']=torch.tensor([[row[2] for row in self.observations]])
        return result
