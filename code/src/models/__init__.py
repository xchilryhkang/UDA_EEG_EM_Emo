"""Models by name. A model takes a batch (dict of tensors, see loader.py) and returns the logits (N, 4)."""
from src.models.linear import Linear
from src.models.model import EEGEM, EEGOnly, EMOnly

MODELS = {"linear": Linear, "em_only": EMOnly, "eeg_em": EEGEM, "eeg_only": EEGOnly}


def build_model(config):
    return MODELS[config["model"]](**config.get("model_args", {}))
