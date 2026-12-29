"""Can a per-person map f, learned on one session, move a person towards the group mean on another session?
(logs/decisions.md, 2026-12-27, check of point 1). Arrays in, numbers out."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ALPHAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)


def group_window_means(x, person, clip, window):
    """Mean over persons at every (clip, window): dict (clip, window) -> vector."""
    keys = np.stack([clip, window], 1)
    uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    sums = np.zeros((len(uniq), x.shape[1]))
    np.add.at(sums, inverse, x.astype(np.float64))
    counts = np.bincount(inverse, minlength=len(uniq))[:, None]
    return {tuple(k): v for k, v in zip(uniq, sums / counts)}


def paired(x, clip, window, means):
    """Rows of x that have a group mean at their (clip, window), and those means."""
    keep = np.array([(c, w) in means for c, w in zip(clip, window)])
    return keep, np.array([means[(c, w)] for c, w in zip(clip[keep], window[keep])])


def fit_ridge(x, y, groups):
    """Ridge x -> y, alpha by grouped folds (groups = clips)."""
    folds = GroupKFold(n_splits=min(6, len(np.unique(groups))))
    errors = []
    for alpha in ALPHAS:
        e = 0.0
        for tr, te in folds.split(x, y, groups):
            model = Ridge(alpha=alpha).fit(x[tr], y[tr])
            e += ((model.predict(x[te]) - y[te]) ** 2).sum()
        errors.append(e)
    return Ridge(alpha=ALPHAS[int(np.argmin(errors))]).fit(x, y)


def shuffled_clips(clip, rng):
    """Every clip mapped to another clip: a derangement."""
    clips = np.unique(clip)
    while True:
        perm = rng.permutation(clips)
        if (perm != clips).all():
            return dict(zip(clips, perm))


def nearest_window(means, clip, window):
    """Group means at (clip, window), or at the last window of that clip if it is shorter."""
    last = {}
    for c, w in means:
        last[c] = max(last.get(c, -1), w)
    return np.array([means[(c, min(w, last[c]))] for c, w in zip(clip, window)])


def _sqrtm(c, inverse=False):
    w, v = np.linalg.eigh(c)
    w = np.clip(w, 1e-12, None)
    return (v * (w ** (-0.5 if inverse else 0.5))) @ v.T


class Coral:
    """Distribution matching without clip timing: z -> (z - mu_p) C_p^-1/2 C_g^1/2 + mu_g, covariances shrunk by
    eps x mean diagonal x I."""

    def __init__(self, eps=0.01):
        self.eps = eps

    def _cov(self, x):
        c = np.cov(x, rowvar=False)
        return c + self.eps * np.mean(np.diag(c)) * np.eye(len(c))

    def fit(self, x_person, x_group):
        x_person, x_group = x_person.astype(np.float64), x_group.astype(np.float64)
        self.mu_p, self.mu_g = x_person.mean(0), x_group.mean(0)
        self.map = _sqrtm(self._cov(x_person), inverse=True) @ _sqrtm(self._cov(x_group))
        return self

    def predict(self, x):
        return (x.astype(np.float64) - self.mu_p) @ self.map + self.mu_g


class Procrustes:
    """Rotation plus shift: z -> (z - mu_x) R + mu_y, R orthogonal minimising ||(X - mu_x) R - (Y - mu_y)||."""

    def fit(self, x, y):
        x, y = x.astype(np.float64), y.astype(np.float64)
        self.mu_x, self.mu_y = x.mean(0), y.mean(0)
        u, _, vt = np.linalg.svd((x - self.mu_x).T @ (y - self.mu_y))
        self.R = u @ vt
        return self

    def predict(self, x):
        return (x.astype(np.float64) - self.mu_x) @ self.R + self.mu_y
