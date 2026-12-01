"""Validation-based checkpoint selection for the student renderer only."""
from dataclasses import dataclass, asdict
import math


@dataclass
class StudentEarlyStopping:
    patience: int = 15
    min_delta: float = 1e-4
    min_epochs: int = 12
    best_value: float = float('inf')
    best_epoch: int = 0
    reference_value: float = float('inf')
    bad_epochs: int = 0

    def update(self, value, epoch):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('Student validation loss is not finite')
        improved = value < self.best_value
        if improved:
            self.best_value, self.best_epoch = value, epoch
        # Keep every new minimum; min_delta controls patience, not best selection.
        if value < self.reference_value - self.min_delta:
            self.reference_value, self.bad_epochs = value, 0
        else:
            self.bad_epochs += 1
        return improved

    def should_stop(self, epoch):
        return epoch >= self.min_epochs and self.bad_epochs >= self.patience

    def state_dict(self):
        return asdict(self)
