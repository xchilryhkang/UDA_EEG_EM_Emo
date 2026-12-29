"""Three EEG encoders, protocol_v2.md section 7. Input: normalised features (N, 310), column = electrode * 5 + band."""
import torch
from torch import nn


class EEGMLP(nn.Sequential):
    """EEG-1: mixes all features, knows nothing about electrodes or bands."""

    def __init__(self, in_dim=310, hidden_dim=128, out_dim=64, dropout=0.3):
        super().__init__(
            nn.Dropout(dropout),
            nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())


class EEGSpatial(nn.Module):
    """EEG-2: one band filter shared by all electrodes, then a few fixed combinations of electrodes."""

    def __init__(self, n_electrodes=62, n_bands=5, band_dim=16, n_spatial=8, out_dim=64, dropout=0.3):
        super().__init__()
        self.shape = (n_electrodes, n_bands)
        # Without the GELU the two linear layers would collapse into one of rank n_spatial * n_bands.
        self.bands = nn.Sequential(nn.Linear(n_bands, band_dim), nn.GELU())
        self.electrodes = nn.Linear(n_electrodes, n_spatial)
        flat = n_spatial * band_dim
        self.out = nn.Sequential(nn.LayerNorm(flat), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(flat, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, x):
        h = self.bands(x.unflatten(1, self.shape))         # (N, electrodes, band_dim)
        h = self.electrodes(h.transpose(1, 2))             # (N, band_dim, n_spatial)
        return self.out(h.transpose(1, 2).flatten(1))


class EEGAttention(nn.Module):
    """EEG-3: one token per electrode and one transformer layer, so the electrode weights depend on the sample."""

    def __init__(self, n_electrodes=62, n_bands=5, dim=32, n_heads=4, feedforward=64, out_dim=64, dropout=0.3):
        super().__init__()
        self.shape = (n_electrodes, n_bands)
        self.token = nn.Linear(n_bands, dim)
        self.position = nn.Parameter(torch.randn(n_electrodes, dim) * 0.02)  # tells the electrodes apart
        self.attention = nn.TransformerEncoderLayer(dim, n_heads, feedforward, dropout, "gelu", batch_first=True,
                                                    norm_first=True)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, out_dim), nn.LayerNorm(out_dim), nn.GELU())

    def forward(self, x):
        tokens = self.token(x.unflatten(1, self.shape)) + self.position
        return self.out(self.attention(tokens).mean(1))


EEG_ENCODERS = {"mlp": EEGMLP, "spatial": EEGSpatial, "attention": EEGAttention}
