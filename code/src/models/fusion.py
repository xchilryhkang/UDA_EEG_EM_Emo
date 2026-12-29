"""Fusion of the two branches, protocol_v2.md section 7."""
import torch
from torch import nn


class ConcatFusion(nn.Module):
    """h_eeg and h_em side by side -> z (N, out_dim)."""

    def __init__(self, in_dim=128, out_dim=64):
        super().__init__()
        self.mix = nn.Sequential(nn.Linear(in_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, h_eeg, h_em):
        return self.mix(torch.cat([h_eeg, h_em], 1))
