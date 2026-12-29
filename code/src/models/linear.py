"""One linear layer on EEG and EM side by side. Only used to try the training code."""
import torch
from torch import nn


class Linear(nn.Module):
    def __init__(self, eeg_dim=310, eye_dim=31, n_classes=4):
        super().__init__()
        self.head = nn.Linear(eeg_dim + eye_dim, n_classes)

    def forward(self, batch):
        return self.head(torch.cat([batch["X_eeg"], batch["X_eye"]], 1))
