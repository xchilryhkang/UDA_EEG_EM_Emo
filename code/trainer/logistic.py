"""Logistic regression, the reference of protocol_v2.md section 7. Runs on the CPU and has no epochs and no randomness."""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def fit_logistic(sets, features):
    """features: ["X_eeg"], ["X_eye"] or both. Same output as train_loop.train, with 0 as the only epoch."""
    x = lambda s: np.concatenate([getattr(s, f) for f in features], 1).astype(np.float64)
    with threadpool_limits(2):  # several runs share the CPU
        model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=5000, random_state=0)  # the penalty is l2
        model.fit(x(sets["train"]), sets["train"].y)
        if model.n_iter_.max() >= model.max_iter:
            raise RuntimeError("logistic regression did not converge")
        probabilities = {(role, session): model.predict_proba(x(s)).astype(np.float32)
                         for role in ("val", "test") for session, s in sets[role].items()}
    return {0: probabilities}, {0: {"coef": torch.from_numpy(model.coef_), "intercept": torch.from_numpy(model.intercept_)}}
