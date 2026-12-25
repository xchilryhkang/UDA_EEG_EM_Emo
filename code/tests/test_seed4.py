"""Checks of the SEED-IV loader. Run from code/: python -m pytest tests"""
import shutil

import numpy as np
import pandas as pd
import pytest

from src.dataloader.seed4 import DATA_DIR, HEAVY_EYE_COLS, load_seed4


def test_shape_and_structure(data):
    assert data.X_eeg.shape == (37575, 310) and data.X_eye.shape == (37575, 31)
    assert data.X_eeg.dtype == data.X_eye.dtype == np.float32
    assert set(data.subject) == set(range(1, 16)) and set(data.session) == {1, 2, 3}
    df = pd.DataFrame({c: getattr(data, c) for c in ("subject", "session", "trial", "window", "y")})
    for (_, _), g in df.groupby(["subject", "session"]):
        clips = g.groupby("trial")["y"].agg(["first", "nunique"])
        assert list(clips.index) == list(range(1, 25)) and (clips["nunique"] == 1).all()
        assert np.bincount(clips["first"]).tolist() == [6, 6, 6, 6]
    assert (df.groupby(["session", "trial"])["y"].nunique() == 1).all()  # same clip, same label for everyone
    windows = df.groupby(["subject", "session", "trial"])["window"]
    assert (windows.diff().dropna() == 1).all()  # windows of a clip are in time order


def test_only_the_fixed_transform_is_applied(data):
    with np.load(DATA_DIR / "seed4_features.npz") as z:
        raw_eeg, raw_eye = z["X_eeg"], z["X_eye"]
    other = np.setdiff1d(np.arange(31), HEAVY_EYE_COLS)
    assert np.array_equal(data.X_eeg, raw_eeg)
    assert np.array_equal(data.X_eye[:, other], raw_eye[:, other], equal_nan=True)
    x = raw_eye[:, HEAVY_EYE_COLS]
    assert np.allclose(data.X_eye[:, HEAVY_EYE_COLS], np.sign(x) * np.log1p(np.abs(x)), equal_nan=True)


def test_missing_eye_is_kept(data):
    missing = ~data.has_eye
    assert missing.sum() == 26 and np.isnan(data.X_eye[missing]).any(1).all()
    assert {*zip(data.session[missing], data.subject[missing], data.trial[missing])} == {(3, 15, 6)}


def test_arrays_are_read_only(data):
    with pytest.raises(ValueError):
        data.X_eeg[0, 0] = 0


def test_misaligned_files_are_rejected(tmp_path):
    shutil.copy(DATA_DIR / "seed4_features.npz", tmp_path)
    meta = pd.read_csv(DATA_DIR / "seed4_meta.csv")
    meta.loc[[0, len(meta) - 1], "label"] = meta.loc[[len(meta) - 1, 0], "label"].to_numpy() + 1
    meta.to_csv(tmp_path / "seed4_meta.csv", index=False)
    with pytest.raises(ValueError, match="label"):
        load_seed4(tmp_path)


def test_same_data_as_csmm(data, csmm_data):
    for name in ("X_eeg", "X_eye", "has_eye", "y", "subject", "session", "trial"):
        a, b = getattr(data, name), getattr(csmm_data, name)
        assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), name
