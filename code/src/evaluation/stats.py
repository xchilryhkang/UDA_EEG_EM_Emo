"""Statistics over the test subjects, protocol_v2.md section 5. The unit is the person (n = 15), never the run."""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.evaluation.metrics import KEY, METRICS


def test_results(chosen, test):
    """Test scores at the chosen epochs: one row per result."""
    test = test.rename(columns={"session": "test_session"}).drop(columns="subject")
    out = chosen.merge(test, on=[*KEY, "test_session", "epoch"], how="left", validate="one_to_one")
    if out[METRICS].isna().any().any():
        raise ValueError("a chosen epoch has no test score")
    return out


def per_subject(results):
    """Mean over session orders and seeds: one row per arm and person. Adds inflation = S - U on the same test session."""
    by_session = results.groupby(["arm", "target", "test_session"])[METRICS].mean()
    out = results.groupby(["arm", "target"])[METRICS].mean()
    inflation = (by_session.loc["S"] - by_session.loc["U"]).groupby("target").mean()
    return pd.concat([out, pd.concat({"S-U": inflation}, names=["arm"])])


def interval(x, n_boot=10000):
    """95% bootstrap interval of the mean, resampling persons."""
    x = np.asarray(x, float)
    means = x[np.random.default_rng(0).integers(0, len(x), (n_boot, len(x)))].mean(1)
    return np.percentile(means, [2.5, 97.5])


def summarise(persons):
    """Mean, standard deviation over persons and interval, in percent."""
    rows = []
    for arm, g in persons.groupby(level="arm", sort=False):
        for m in METRICS:
            lo, hi = 100 * interval(g[m])
            rows.append(dict(arm=arm, metric=m, mean=100 * g[m].mean(), sd=100 * g[m].std(), lo=lo, hi=hi, n=len(g)))
    return pd.DataFrame(rows)


def compare(a, b):
    """a, b: per_subject tables of two configurations. Paired difference a - b, in percentage points."""
    rows = []
    for arm in ("U", "S", "S-U"):
        d = 100 * (a.loc[arm] - b.loc[arm])
        if d.isna().any().any():
            raise ValueError("the two configurations have different test subjects")
        for m in METRICS:
            lo, hi = interval(d[m])
            rows.append(dict(arm=arm, metric=m, diff=d[m].mean(), lo=lo, hi=hi, better=int((d[m] > 0).sum()), n=len(d),
                             p=wilcoxon(d[m]).pvalue if d[m].any() else 1.0))
    return pd.DataFrame(rows)
