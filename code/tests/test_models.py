"""Shapes, sizes and basic behaviour of the model parts."""
import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression

from src.dataloader.splits import RunKey, load_splits
from src.evaluation.metrics import scores
from src.models import build_model
from src.models.em_enc import EMEncoder
from trainer.runner import run_once


def n_parameters(module):
    return sum(p.numel() for p in module.parameters())


def test_em_encoder(normalized):
    torch.manual_seed(0)
    enc = EMEncoder()
    assert n_parameters(enc) == 6464  # protocol v2, section 7
    x = torch.from_numpy(normalized.X_eye[:32].copy())
    assert enc(x).shape == (32, 64)
    assert not torch.equal(enc(x), enc(x))  # dropout is on in training
    enc.eval()
    h = enc(x)
    assert torch.equal(h, enc(x)) and torch.isfinite(h).all()
    assert torch.allclose(h[:1], enc(x[:1]), atol=1e-5)  # a window does not depend on the others in its batch
    enc(x).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in enc.parameters())


def test_em_only_uses_eye_data_only(normalized):
    model = build_model({"model": "em_only"}).eval()
    assert n_parameters(model) == 6464 + 260
    batch = {"X_eeg": torch.randn(8, 310), "X_eye": torch.from_numpy(normalized.X_eye[:8].copy())}
    logits = model(batch)
    assert logits.shape == (8, 4) and torch.equal(logits, model({**batch, "X_eeg": torch.randn(8, 310)}))


def test_logistic_matches_sklearn(normalized, tmp_path):
    config = {"model": "logistic", "model_args": {"features": ["X_eye"]}, "seeds": [0]}
    key = RunKey(1, 15)
    record = run_once(normalized, load_splits(), key, config, "cpu", tmp_path, save=["weights"])
    fit = (normalized.session == 1) & (normalized.subject <= 12)
    test = (normalized.session == 3) & (normalized.subject == 15)
    x, y = normalized.X_eye.astype(float), normalized.y
    expected = LogisticRegression(C=1.0, max_iter=5000).fit(x[fit], y[fit]).score(x[test], y[test])
    row = next(r for r in record["test"] if r[0] == 3)
    assert row[2] == 0 and np.isclose(scores([row[3:]])["acc"][0], expected)
    assert (tmp_path / "runs" / key.stem / "weights.pt").exists()


@pytest.mark.parametrize("name, size, total", [("mlp", 48448, 63556), ("spatial", 9240, 24348),
                                               ("attention", 12960, 28068)])
def test_eeg_encoders_and_fusion(normalized, name, size, total):
    torch.manual_seed(0)
    model = build_model({"model": "eeg_em", "model_args": {"eeg": name}})
    assert n_parameters(model.eeg) == size and n_parameters(model) == total  # protocol v2, section 7
    batch = {k: torch.from_numpy(getattr(normalized, k)[:16].copy()) for k in ("X_eeg", "X_eye")}
    model(batch).sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    logits = model(batch)
    assert logits.shape == (16, 4) and model.eeg(batch["X_eeg"]).shape == (16, 64)
    assert torch.allclose(logits[:1], model({k: v[:1] for k, v in batch.items()}), atol=1e-5)
    for k in batch:  # both modalities matter
        assert not torch.allclose(logits, model({**batch, k: torch.zeros_like(batch[k])}))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_attention_is_reproducible_on_the_gpu(normalized):
    config = {"model": "eeg_em", "model_args": {"eeg": "attention"},
              "train": {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 256, "epochs": 2}}
    a, b = (run_once(normalized, load_splits(), RunKey(1, 15), config, "cuda") for _ in range(2))
    assert a["val"] == b["val"] and a["test"] == b["test"]
