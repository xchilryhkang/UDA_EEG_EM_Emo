"""Complete models: batch (see loader.py) -> logits (N, 4)."""
from torch import nn

from src.models.cls import Classifier
from src.models.eeg_enc import EEG_ENCODERS
from src.models.em_enc import EMEncoder
from src.models.fusion import ConcatFusion


class EMOnly(nn.Module):
    """The eye-movement branch alone."""

    def __init__(self, encoder=None, classifier=None):
        super().__init__()
        self.encoder = EMEncoder(**(encoder or {}))
        self.classifier = Classifier(**(classifier or {}))

    def forward(self, batch):
        return self.classifier(self.encoder(batch["X_eye"]))


class EEGOnly(nn.Module):
    """The EEG branch alone. eeg: a name in EEG_ENCODERS."""

    def __init__(self, eeg, eeg_args=None):
        super().__init__()
        self.encoder = EEG_ENCODERS[eeg](**(eeg_args or {}))
        self.classifier = Classifier()

    def forward(self, batch):
        return self.classifier(self.encoder(batch["X_eeg"]))


class EEGEM(nn.Module):
    """EEG branch and eye-movement branch, trained together. eeg: a name in EEG_ENCODERS."""

    def __init__(self, eeg, eeg_args=None, em_args=None):
        super().__init__()
        self.eeg = EEG_ENCODERS[eeg](**(eeg_args or {}))
        self.em = EMEncoder(**(em_args or {}))
        self.fusion = ConcatFusion()
        self.classifier = Classifier()

    def forward(self, batch):
        return self.classifier(self.fusion(self.eeg(batch["X_eeg"]), self.em(batch["X_eye"])))
