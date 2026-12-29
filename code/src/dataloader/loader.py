"""Batches of tensors from one set of splits.py. Every set has its own loader; the trainer decides when to use which."""
from dataclasses import fields

import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler


class WindowDataset(Dataset):
    """Indexed with a list of positions, so that a whole batch is read at once. Only the training set has "y"."""

    def __init__(self, data_set):
        self.tensors = {f.name: torch.from_numpy(getattr(data_set, f.name)) for f in fields(data_set)}

    def __len__(self):
        return len(self.tensors["X_eeg"])

    def __getitem__(self, index):
        return {name: t[index] for name, t in self.tensors.items()}


def make_loader(data_set, batch_size, shuffle, seed=None, drop_last=False):
    """Yields dicts of CPU tensors: X_eeg, X_eye, eye_mask, subject, session, trial, row, and y for the training set.

    shuffle=True (training) needs a seed: same seed, same batches, with a new order in every epoch.
    shuffle=False (prediction) keeps the row order of the set.
    """
    if shuffle and seed is None:
        raise ValueError("a shuffled loader needs a seed")
    dataset = WindowDataset(data_set)
    # An own generator: the batches do not depend on the model, and the loader does not change the model's randomness.
    generator = torch.Generator().manual_seed(seed or 0)
    order = RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
    return DataLoader(dataset, sampler=BatchSampler(order, batch_size, drop_last), batch_size=None, generator=generator)
