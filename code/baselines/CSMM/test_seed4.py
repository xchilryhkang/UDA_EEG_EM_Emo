"""Leakage and correctness checks of protocol_v1.md section 8. Run: python -m pytest test_seed4.py"""
import numpy as np
import pytest
import torch

import seed4_data as sd
from main_SANN_IV import train_alignment
from modalFusionModels.contrastiveModel_IV import EFCL_seed_final
from source_select import Source_Select


@pytest.fixture(scope='module')
def data():
    return sd.Seed4()


KEYS = list(sd.iter_keys('csmm', seeds=(0,)))


def test_fold_copy_matches_project():
    copy = sd.HERE / 'protocols' / 'folds_v1.json'
    assert copy.read_text(encoding='utf-8') == sd.FOLDS_FILE.read_text(encoding='utf-8')


def test_folds(data):
    for s in sd.SESSIONS:
        assert sorted(data.clips(s, sd.FOLDS)) == list(range(1, 25))
        for f in sd.FOLDS:
            m = (data.session == s) & (data.subject == 1)
            labels = [data.y[m & (data.trial == c)][0] for c in data.clips(s, f)]
            assert np.bincount(labels, minlength=4).tolist() == [2, 2, 2, 2]


def test_no_leakage(data):
    test_sets = {}
    for k in KEYS:
        r = sd.split_rows(data, k)
        clips = {n: set(data.trial[x]) for n, x in r.items()}
        subjects = {n: set(data.subject[x]) for n, x in r.items()}
        test_clips = set(data.clips(k.session, [k.test_fold]))
        assert all((data.session[x] == k.session).all() for x in r.values())
        assert subjects['tgt_unl'] == subjects['tgt_test'] == {k.target}
        assert len(subjects['src_train']) == 12 and len(subjects['src_val']) == 2
        assert not subjects['src_train'] & subjects['src_val']
        assert k.target not in subjects['src_train'] | subjects['src_val']
        assert clips['tgt_test'] == test_clips
        assert len(clips['src_train']) == 16 and clips['src_train'] == clips['src_val']
        if k.arm == 'U':
            assert not test_clips & clips['src_train']
        else:
            assert test_clips < clips['src_train']
        if k.mode == 'inductive':
            assert not np.intersect1d(r['tgt_unl'], r['tgt_test']).size
        else:
            assert len(clips['tgt_unl']) == 24
        for n in ('src_train', 'tgt_test'):
            assert set(data.y[r[n]]) == {0, 1, 2, 3}
        first = test_sets.setdefault((k.session, k.target, k.test_fold), r['tgt_test'])
        assert np.array_equal(first, r['tgt_test'])


def test_normalisation(data):
    # session 3, subject 15, clip 6 holds the windows without eye data
    for k in (k for k in KEYS if k.session == 3 and k.target in (1, 15) and k.s_variant != 'g2'):
        src, val, unl, test, rows = sd.build_splits(data, k)
        assert not hasattr(unl, 'y') and not hasattr(test, 'y')
        for sp in (src, val, unl, test):
            assert np.isfinite(sp.X_eeg).all() and np.isfinite(sp.X_eye).all()
        for sp in (src, val, unl):
            for p in np.unique(sp.subject):
                m = sp.subject == p
                assert np.abs(sp.X_eeg[m].mean(0)).max() < 1e-3 and np.abs(sp.X_eeg[m].std(0) - 1).max() < 1e-2
                assert np.abs(sp.X_eye[m & sp.eye_mask].mean(0)).max() < 1e-3
        fit = data.X_eeg[sd.split_rows(data, k)['tgt_unl']].astype(np.float64)
        expected = (data.X_eeg[rows] - fit.mean(0)) / (fit.std(0) + 1e-6)
        assert np.allclose(test.X_eeg, expected, atol=1e-4)


def make_fusion(queue=64):
    torch.manual_seed(0)
    return EFCL_seed_final(dict(embed_dim=64, eeg_dim=128, eye_dim=256, temp=0.5, queue_size=queue, momentum=0.9))


def test_source_select_picks_most_confused():
    class Fake(torch.nn.Module):  # domain head that says "target" when the first feature is large
        def forward(self, input_data, alpha):
            x = input_data[:, :1]
            return None, torch.log_softmax(torch.cat([-x, x], 1), 1)
    target = torch.ones(8, 2)
    assert Source_Select(Fake(), [-3 * target, target, -target], target) == 1


def test_true_pair_is_never_a_negative(monkeypatch):
    seen = []
    real = torch.multinomial
    monkeypatch.setattr(torch, 'multinomial', lambda w, n: seen.append(w) or real(w, n))
    make_fusion()(torch.randn(32, 128), torch.randn(32, 256), idx=torch.arange(32), labels=torch.zeros(32))
    assert len(seen) == 2 and all((w.diagonal() == 0).all() for w in seen)


def test_fusion_queue_and_gradients():
    net = make_fusion()
    before = net.EEG_encoder_m.attention_1.qkv.weight.clone()
    for _ in range(3):
        losses = net(torch.randn(32, 128), torch.randn(32, 256), idx=torch.arange(32), labels=torch.zeros(32))
        sum(losses[:3]).backward()
    assert int(net.queue_ptr) == 32 and (net.idx_queue >= 0).all()
    assert net.eye_encoder.attention_1.projection.weight.grad is not None
    assert all(p.grad is None for p in net.EEG_encoder_m.parameters())
    assert torch.allclose(before, net.EEG_encoder_m.attention_1.qkv.weight, atol=1e-6)  # no optimiser step, so no drift


def test_alignment_learns():
    from subjectAlignedModels.SANN_eye import SANN_eye, weight_init
    torch.manual_seed(0)
    y = torch.arange(4).repeat(40)
    centres = 3 * torch.randn(4, 31)
    sample = lambda: centres[y] + torch.randn(160, 31)
    net = SANN_eye()
    net.apply(weight_init)
    train_alignment(net, [sample() for _ in range(3)], [y] * 3, sample(),
                    dict(lr=0.002, weight_decay=1e-3, batch_size=64, epochs=15))
    assert (net(sample(), alpha=0)[0].argmax(1) == y).float().mean() > 0.9


def test_same_seed_same_result(data):
    import yaml
    from main_modalFusion import HERE, run_once
    cfg = yaml.safe_load((HERE / 'configs' / 'eeg_eye.yaml').read_text(encoding='utf-8'))
    cfg['align']['epochs'] = cfg['fusion']['epochs'] = 1
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    a, b = (run_once(data, KEYS[0], cfg, device)[0] for _ in range(2))
    assert np.allclose(a, b, atol=1e-4) and np.allclose(a.sum(1), 1, atol=1e-5)
