"""Checks of the batches."""
import numpy as np
import pytest
import torch

from src.dataloader.loader import make_loader
from src.dataloader.normalize import build_splits
from src.dataloader.splits import RunKey, load_folds, split_rows


@pytest.fixture(scope="module")
def splits(data):
    # person 15 in session 3 has the windows without eye data
    return build_splits(data, split_rows(data, load_folds(), RunKey(3, 15, "A")))


def join(loader):
    batches = list(loader)
    return {name: torch.cat([b[name] for b in batches]).numpy() for name in batches[0]}


def order(split, epoch):
    """Position in the split of every window of an epoch, found from the features."""
    position = {x.tobytes(): i for i, x in enumerate(split.X_eeg)}
    assert len(position) == len(split)
    return np.array([position[x.tobytes()] for x in epoch["X_eeg"]])


def test_batch_content(splits):
    batch = next(iter(make_loader(splits["src_train"], 64, shuffle=True, seed=0)))
    assert batch["X_eeg"].shape == (64, 310) and batch["X_eye"].shape == (64, 31)
    assert batch["X_eeg"].dtype == torch.float32 and batch["y"].dtype == torch.int64
    assert len(batch["subject"].unique()) > 1  # persons are mixed
    for name in ("tgt_unl", "tgt_test"):
        batch = next(iter(make_loader(splits[name], 64, shuffle=False)))
        assert set(batch) == {"X_eeg", "X_eye", "eye_mask", "subject", "trial"}


@pytest.mark.parametrize("name", ["src_train", "tgt_unl"])
def test_an_epoch_uses_every_window_once_and_keeps_rows_together(splits, name):
    split = splits[name]
    epoch = join(make_loader(split, 64, shuffle=True, seed=0))
    idx = order(split, epoch)
    assert np.array_equal(np.sort(idx), np.arange(len(split))) and not np.array_equal(idx, np.sort(idx))
    for field, values in epoch.items():
        assert np.array_equal(values, getattr(split, field)[idx]), field


def test_prediction_keeps_all_rows_in_order(splits):
    for name, split in splits.items():
        for field, values in join(make_loader(split, 64, shuffle=False)).items():
            assert np.array_equal(values, getattr(split, field)), (name, field)


def test_seed_controls_the_order(splits):
    split = splits["src_train"]

    def two_epochs(seed):
        loader = make_loader(split, 64, shuffle=True, seed=seed)
        return [order(split, join(loader)) for _ in range(2)]

    a, b, c = two_epochs(0), two_epochs(0), two_epochs(1)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], a[1]) and not np.array_equal(a[0], c[0])
    with pytest.raises(ValueError):
        make_loader(split, 64, shuffle=True)


def test_loader_and_model_randomness_are_separate(splits):
    split = splits["tgt_unl"]
    expected = order(split, join(make_loader(split, 64, shuffle=True, seed=0)))
    torch.manual_seed(5)
    state = torch.get_rng_state()
    got = order(split, join(make_loader(split, 64, shuffle=True, seed=0)))
    join(make_loader(splits["src_val"], 64, shuffle=False))
    assert np.array_equal(expected, got) and torch.equal(state, torch.get_rng_state())


def test_leftover_batch(splits):
    n = len(splits["tgt_unl"])
    sizes = [len(b["X_eeg"]) for b in make_loader(splits["tgt_unl"], 64, shuffle=True, seed=0)]
    assert sum(sizes) == n and sizes[-1] == n % 64
    assert [len(b["X_eeg"]) for b in make_loader(splits["tgt_unl"], 64, True, seed=0, drop_last=True)] == [64] * (n // 64)
