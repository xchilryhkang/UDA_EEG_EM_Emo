"""Emotion classifier on top of an encoder or the fusion, protocol_v2.md section 7."""
from torch import nn


class Classifier(nn.Sequential):
    """Features (N, in_dim) -> logits (N, n_classes)."""

    def __init__(self, in_dim=64, n_classes=4, dropout=0.5):
        super().__init__(nn.Dropout(dropout), nn.Linear(in_dim, n_classes))
