"""Class probabilities of one set, in row order."""
import torch

from src.dataloader.loader import make_loader


def to_device(batch, device):
    return {name: t.to(device) for name, t in batch.items()}


@torch.no_grad()
def predict(model, data_set, device):
    model.eval()
    logits = [model(to_device(b, device)) for b in make_loader(data_set, 4096, shuffle=False)]
    return torch.cat(logits).softmax(1).cpu().numpy()
