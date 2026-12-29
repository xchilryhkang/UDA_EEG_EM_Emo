"""Training loop on the labelled training subjects. It gets no label of a validation or test subject."""
import numpy as np
import torch
from torch.nn.functional import cross_entropy

from src.dataloader.loader import make_loader
from src.dataloader.mix import MIXERS
from trainer.predict import predict, to_device


def train(model, sets, config, seed, device, keep_weights=False):
    """Trains for all epochs and predicts after each one; there is no early stopping and no choice here.

    Returns {epoch: {(role, session): probabilities}} and {epoch: weights} (empty unless keep_weights).
    """
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    mix = config.get("mix")  # sample1.md: new mixed samples at the start of every epoch
    if mix:
        rng = np.random.default_rng([seed, 1])  # own stream, so the draws do not depend on the model
    else:
        loader = make_loader(sets["train"], config["batch_size"], shuffle=True, seed=seed, drop_last=True)
    probabilities, weights = {}, {}
    for epoch in range(1, config["epochs"] + 1):
        if mix:
            mixer = MIXERS[mix.get("mode", "same_clip")]  # same_clip: sample1.md; across_clips: sample 2, option 1
            options = {key: v for key, v in mix.items() if key != "mode"}
            loader = make_loader(mixer(sets["train"], rng, **options), config["batch_size"], shuffle=True,
                                 seed=seed + 1000 * epoch, drop_last=True)
        model.train()
        for batch in loader:
            batch = to_device(batch, device)
            loss = cross_entropy(model(batch), batch["y"])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        probabilities[epoch] = {(role, session): predict(model, s, device)
                                for role in ("val", "test") for session, s in sets[role].items()}
        if keep_weights:
            weights[epoch] = {name: t.detach().cpu().clone() for name, t in model.state_dict().items()}
    return probabilities, weights
