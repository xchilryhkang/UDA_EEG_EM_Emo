"""Eye-movement encoder, protocol_v2.md section 7."""
from torch import nn


class EMEncoder(nn.Sequential):
    """Normalised eye features (N, in_dim) -> h_em (N, out_dim)."""

    def __init__(self, in_dim=31, hidden_dim=64, out_dim=64, dropout=0.5):
        super().__init__(
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())
