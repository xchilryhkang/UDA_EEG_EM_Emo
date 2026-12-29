"""One call at the start of every run, before the model is created."""
import os
import random

import numpy as np
import torch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic matrix products on the GPU


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU and all GPUs
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
