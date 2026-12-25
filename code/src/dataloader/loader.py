"""Batches of tensors from one set of normalize.py. Every set has its own loader; the trainer decides when to use which."""
from dataclasses import fields

import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


class WindowDataset(Dataset):
    """Indexed with a list of positions, so that a whole batch is read at once. A target set has no "y"."""

    def __init__(self, split):
        self.tensors = {f.name: torch.from_numpy(getattr(split, f.name)) for f in fields(split)}

    def __len__(self):
        return len(self.tensors["X_eeg"])

    def __getitem__(self, index):
        return {name: t[index] for name, t in self.tensors.items()}


def make_loader(split, batch_size, shuffle, seed=None, drop_last=False):
    """Yields dicts of CPU tensors: X_eeg, X_eye, eye_mask, subject, trial, and y for source sets.

    shuffle=True (training) needs a seed: same seed, same batches, with a new order in every epoch.
    shuffle=False (prediction) keeps the row order of the set.
    """
    if shuffle and seed is None:
        raise ValueError("a shuffled loader needs a seed")
    dataset = WindowDataset(split)
    # An own generator: the batches do not depend on the model, and the loader does not change the model's randomness.
    generator = torch.Generator().manual_seed(seed or 0)
    order = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, sampler=BatchSampler(order, batch_size, drop_last), batch_size=None, generator=generator)
