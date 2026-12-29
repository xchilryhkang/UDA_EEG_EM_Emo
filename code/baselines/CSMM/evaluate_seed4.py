"""Metrics of protocol_v1.md section 7.3, computed from the saved predictions.

  python evaluate_seed4.py --exp csmm_seed4
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import seed4_data as sd

METRICS = ['macro_f1', 'acc', 'bacc', 'clip_acc']
RUN = ['method', 'arm', 'mode', 's_variant', 'session', 'target', 'test_fold', 'seed']


def clip_table(pred):
    """One entry per (run, class, clip-in-class): window counts per predicted class, and clip-vote hit."""
    p = pred[['p0', 'p1', 'p2', 'p3']].to_numpy()
    df = pred[RUN + ['trial', 'label']].copy()
    for c in range(sd.N_CLASSES):
        df[f'n{c}'] = p.argmax(1) == c
        df[f'l{c}'] = np.log(p[:, c] + 1e-12)
    clips = df.groupby(RUN + ['label', 'trial'], sort=True).agg(
        {**{f'n{c}': 'sum' for c in range(4)}, **{f'l{c}': 'mean' for c in range(4)}}).reset_index()
    clips['hit'] = clips[['l0', 'l1', 'l2', 'l3']].to_numpy().argmax(1) == clips['label']
    runs = clips[RUN].drop_duplicates().reset_index(drop=True)
    assert len(clips) == 8 * len(runs), 'every run must have 2 test clips per emotion'
    counts = clips[['n0', 'n1', 'n2', 'n3']].to_numpy(float).reshape(-1, 4, 2, 4)
    return runs, counts, clips['hit'].to_numpy(float).reshape(-1, 4, 2)


def scores(cm, hits):
    """cm: (runs, true, predicted); hits: (runs, class, clip). Returns (runs, metrics)."""
    tp = np.einsum('rcc->rc', cm)
    support, predicted = cm.sum(2), cm.sum(1)
    return np.stack([(2 * tp / (support + predicted)).mean(1), tp.sum(1) / support.sum(1),
                     (tp / support).mean(1), hits.mean((1, 2))], 1)


def per_target(runs, values):
    """Average s_variant, then fold and seed: one row per method, arm, mode, session, target."""
    df = pd.concat([runs, pd.DataFrame(values, columns=METRICS)], axis=1)
    df = df.groupby([c for c in RUN if c != 's_variant'])[METRICS].mean()
    return df.groupby(['method', 'arm', 'mode', 'session', 'target'])[METRICS].mean()


def bootstrap(runs, counts, hits, n_boot, rng):
    """Resample targets, and test clips within each class (same clips for every target, as in the data)."""
    fold_id = runs.groupby(['session', 'test_fold']).ngroup().to_numpy()
    r, c = np.arange(len(runs))[:, None, None], np.arange(4)[None, :, None]
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, 2, (fold_id.max() + 1, 4, 2))[fold_id]
        pt = per_target(runs, scores(counts[r, c, pick].sum(2), hits[r, c, pick]))
        wide = pt.unstack('target')
        t = rng.choice(wide.columns.get_level_values('target').unique(), wide.columns.levels[1].size)
        draws.append(pd.concat({m: wide[m][t].mean(axis=1) for m in METRICS}, axis=1))
    return draws


def interval(draws):
    lo, hi = np.percentile(np.stack([100 * d.to_numpy() for d in draws]), [2.5, 97.5], axis=0)
    return lo, hi


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='csmm_seed4')
    ap.add_argument('--n-boot', type=int, default=1000)
    args = ap.parse_args()
    out_dir, res_dir = sd.CODE_DIR / 'outputs' / args.exp, sd.CODE_DIR / 'results' / args.exp

    pred = pd.concat([pd.read_parquet(f) for f in sorted((out_dir / 'parts').glob('*.parquet'))], ignore_index=True)
    (out_dir / 'predictions').mkdir(exist_ok=True)
    for (method, arm, mode), g in pred.groupby(['method', 'arm', 'mode']):
        g.to_parquet(out_dir / 'predictions' / f'{method}_{arm}_{mode}.parquet', index=False)
        n, full = len(g.drop_duplicates(RUN)), 405 if arm == 'U' else 810
        print(f'{method} {arm} {mode}: {n}/{full} runs' + ('' if n == full else '   *** INCOMPLETE ***'))

    runs, counts, hits = clip_table(pred)
    values = scores(counts.sum(2), hits)
    pd.concat([runs, pd.DataFrame(values, columns=METRICS)], axis=1).to_csv(res_dir / 'per_run.csv', index=False)
    pt = per_target(runs, values)
    pt.to_csv(res_dir / 'per_target.csv')

    group = ['method', 'arm', 'mode']
    draws = bootstrap(runs, counts, hits, args.n_boot, np.random.default_rng(0))
    pooled = pt.groupby(group + ['target']).mean()
    pooled_draws = [d.groupby(group).mean() for d in draws]
    tables = []
    for name, table, dr, by in (('session', pt, draws, group + ['session']), ('all', pooled, pooled_draws, group)):
        mean, sd_ = 100 * table.groupby(by).mean(), 100 * table.groupby(by).std()
        lo, hi = interval(dr)
        for i, idx in enumerate(mean.index):
            row = dict(zip(by, idx), **({'session': 'all'} if name == 'all' else {}))
            for j, m in enumerate(METRICS):
                row.update({m: mean.iloc[i, j], f'{m}_sd': sd_.iloc[i, j], f'{m}_lo': lo[i, j], f'{m}_hi': hi[i, j]})
            tables.append(row)
    summary = pd.DataFrame(tables)
    summary.to_csv(res_dir / 'summary.csv', index=False)
    print('\nMean over targets (%), sd over targets, 95% bootstrap interval')
    print(summary[group + ['session'] + [m + s for m in METRICS[:2] for s in ('', '_sd', '_lo', '_hi')]
                  + METRICS[2:]].round(2).to_string(index=False))

    # inflation = S - U, paired over targets
    rows = []
    for (method, mode), g in pooled.groupby(['method', 'mode']):
        arms = {a: x.droplevel(group) for a, x in g.groupby('arm')}
        if set(arms) != {'U', 'S'}:
            continue
        diff = 100 * (arms['S'] - arms['U']).dropna()
        boot = np.stack([100 * (d.loc[(method, 'S', mode)] - d.loc[(method, 'U', mode)]).to_numpy()
                         for d in pooled_draws])
        for j, m in enumerate(METRICS):
            lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
            rows.append(dict(method=method, mode=mode, metric=m, inflation=diff[m].mean(), lo=lo, hi=hi,
                             wins=int((diff[m] > 0).sum()), n=len(diff),
                             p=wilcoxon(diff[m]).pvalue if diff[m].any() else 1.0))
    if rows:
        infl = pd.DataFrame(rows)
        infl.to_csv(res_dir / 'inflation.csv', index=False)
        print('\nInflation S - U (percentage points)')
        print(infl.round(4).to_string(index=False))
