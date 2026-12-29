"""Check 4 of protocol_v2.md section 6: statistics come from the same person and session only."""
from dataclasses import replace

import numpy as np
import pytest

from src.dataloader.normalize import normalize


def test_every_person_and_session_has_mean_0_and_sd_1(data, normalized):
    assert np.isfinite(normalized.X_eeg).all() and np.isfinite(normalized.X_eye).all()
    for person in range(1, 16):
        for session in (1, 2, 3):
            own = (data.subject == person) & (data.session == session)
            for x in (normalized.X_eeg[own], normalized.X_eye[own & data.has_eye]):
                assert np.abs(x.mean(0)).max() < 1e-3 and np.abs(x.std(0) - 1).max() < 1e-2


# The user's table, for target 15, training session 1, validation session 2 and test session 3.
@pytest.mark.parametrize("people, session", [(range(1, 13), 1), ((13, 14), 2), ((15,), 1), ((15,), 3)],
                         ids=["train", "val", "target-adapt", "target-test"])
def test_statistics_source(data, normalized, people, session):
    for person in people:
        own = (data.subject == person) & (data.session == session)
        for raw, z, seen in ((data.X_eeg, normalized.X_eeg, own), (data.X_eye, normalized.X_eye, own & data.has_eye)):
            ref = raw[seen].astype(np.float64)
            assert np.allclose(z[seen], (raw[seen] - ref.mean(0)) / (ref.std(0) + 1e-6), atol=1e-4)


def test_other_people_and_sessions_have_no_influence(data, normalized):
    """Corrupt person 15 in session 3: nothing else may change."""
    hit = (data.subject == 15) & (data.session == 3)
    eeg, eye = data.X_eeg.copy(), data.X_eye.copy()
    eeg[hit] = eeg[hit] ** 2 + 1000
    eye[hit] = eye[hit] ** 2 + 1000
    after = normalize(replace(data, X_eeg=eeg, X_eye=eye))
    assert np.array_equal(after.X_eeg[~hit], normalized.X_eeg[~hit])
    assert np.array_equal(after.X_eye[~hit], normalized.X_eye[~hit])
    assert not np.array_equal(after.X_eeg[hit], normalized.X_eeg[hit])


def test_only_missing_eye_cells_become_zero(data, normalized):
    bad = ~data.has_eye
    was_nan = np.isnan(data.X_eye[bad])
    assert bad.sum() == 26 and (was_nan.sum(1) == 8).all()
    assert (normalized.X_eye[bad][was_nan] == 0).all() and (normalized.X_eye[bad][~was_nan] != 0).all()
    assert np.array_equal(normalized.has_eye, data.has_eye)


def test_raw_data_stay_and_cannot_be_normalised_twice(data, normalized, csmm_data):
    assert np.array_equal(data.X_eeg, csmm_data.X_eeg)
    assert np.array_equal(data.X_eye, csmm_data.X_eye, equal_nan=True)
    with pytest.raises(ValueError):
        normalize(normalized)
