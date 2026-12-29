"""The structure every dataset loader returns, so that later steps never depend on one dataset."""
from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class EmotionData:
    """One row = one window. Loaders return raw features with missing eye values as NaN; see normalize.py."""
    name: str
    class_names: tuple
    X_eeg: np.ndarray    # (N, eeg_dim) float32
    X_eye: np.ndarray    # (N, eye_dim) float32
    has_eye: np.ndarray  # (N,) bool, False where the eye features are missing
    y: np.ndarray        # (N,) int64, index into class_names
    subject: np.ndarray  # (N,)
    session: np.ndarray  # (N,)
    trial: np.ndarray    # (N,) clip number within the session
    window: np.ndarray   # (N,) position of the window within the clip
    normalized: bool = False

    def __post_init__(self):
        arrays = {f.name: getattr(self, f.name) for f in fields(self) if f.type is np.ndarray}
        if len({len(a) for a in arrays.values()}) != 1:
            raise ValueError(f"{self.name}: arrays have different lengths")
        if self.y.min() < 0 or self.y.max() >= len(self.class_names):
            raise ValueError(f"{self.name}: a label is outside class_names")
        if not np.isfinite(self.X_eeg).all() or not np.isfinite(self.X_eye[self.has_eye]).all():
            raise ValueError(f"{self.name}: a feature marked as present is not finite")
        for a in arrays.values():
            a.setflags(write=False)  # shared by all runs

    def __len__(self):
        return len(self.y)
