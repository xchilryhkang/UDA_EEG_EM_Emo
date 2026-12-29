"""Z-score per person and session, protocol_v2.md section 3. Done once for the whole dataset, without labels."""
from dataclasses import replace

import numpy as np


def zscore(x, reference):
    """Z-score x with the mean and standard deviation of reference."""
    reference = reference.astype(np.float64)
    return ((x - reference.mean(0)) / (reference.std(0) + 1e-6)).astype(np.float32)


def normalize(data):
    """Each (person, session) uses the statistics of its own windows, whatever set it is used in later.

    Windows without eye data give no eye statistics. Afterwards the missing eye values (NaN cells only) become 0;
    has_eye still marks these windows.
    """
    if data.normalized:
        raise ValueError("the data are already normalised")
    X_eeg, X_eye = np.empty_like(data.X_eeg), np.empty_like(data.X_eye)
    for person, session in np.unique(np.stack([data.subject, data.session], 1), axis=0):
        own = (data.subject == person) & (data.session == session)
        X_eeg[own] = zscore(data.X_eeg[own], data.X_eeg[own])
        X_eye[own] = np.nan_to_num(zscore(data.X_eye[own], data.X_eye[own & data.has_eye]), nan=0.0)
    return replace(data, X_eeg=X_eeg, X_eye=X_eye, normalized=True)
