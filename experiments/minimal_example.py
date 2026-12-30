"""Minimal working example of the misspecification gap and its correction.

Needs only numpy and scikit-learn, no data files, and runs in a few seconds:

    python experiments/minimal_example.py

A library of N candidates has a latent quality z = x.w. The measured outcome is
y = h(z) + noise, with h chosen so that the upper tail of y is compressed,
Gaussian, or long. A ridge surrogate is fitted on a training slice, the K
candidates with the highest predicted score are selected from the pool, and
three forecasts of the batch mean are compared with what the batch delivers:

  reported     mean surrogate score of the batch
  isotonic     isotonic regression of outcome on score, fitted on a held-out slice
  tail-linear  isotonic below the 80th percentile of held-out scores,
               least-squares line above it

Gaps are (forecast - realized) / ceiling, where ceiling is the gain of the
truly best K candidates over the training median. The selected batch is the
same for all three forecasts; only the forecast changes.
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV

N, D, NTRAIN, NCAL, K, SEEDS = 20000, 30, 1500, 1500, 20, 20
GAUSS_Q = 3.449049  # (q99 - q50) / (q75 - q50) for a Gaussian

SHAPES = {
    'compressed upper tail': lambda z: 2.0 * np.tanh(z / 1.2),
    'Gaussian': lambda z: z,
    'long upper tail': lambda z: np.sinh(z / 1.2),
}


def tail_index(y):
    """Upper-tail compression index: below 1 is compressed, above 1 is long."""
    q50, q75, q99 = np.percentile(y, [50, 75, 99])
    return float(((q99 - q50) / (q75 - q50)) / GAUSS_Q)


def iso_fit(x, y):
    ir = IsotonicRegression(out_of_bounds='clip').fit(x, y)
    return lambda v: ir.predict(np.asarray(v, float))


def lin_fit(x, y):
    b = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())
    a = float(y.mean() - b * x.mean())
    return lambda v: a + b * np.asarray(v, float)


def tail_linear_fit(x, y):
    g = iso_fit(x, y)
    thr = np.quantile(x, 0.8)
    m = x >= thr
    t = lin_fit(x[m], y[m])
    return lambda v: np.where(np.asarray(v, float) >= thr, t(v), g(v))


def one_round(h, seed):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    w = rng.standard_normal(D) / np.sqrt(D)
    y = h(X @ w) + 0.3 * rng.standard_normal(N)
    idx = rng.permutation(N)
    tr, cal, pool = idx[:NTRAIN], idx[NTRAIN:NTRAIN + NCAL], idx[NTRAIN + NCAL:]

    model = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(X[tr], y[tr])
    s_cal, s_pool = model.predict(X[cal]), model.predict(X[pool])
    top = np.argsort(-s_pool)[:K]
    best = np.argsort(-y[pool])[:K]

    base = float(np.median(y[tr]))
    realized = float(y[pool][top].mean()) - base
    ceiling = float(y[pool][best].mean()) - base
    forecast = {
        'reported': float(s_pool[top].mean()) - base,
        'isotonic': float(iso_fit(s_cal, y[cal])(s_pool[top]).mean()) - base,
        'tail-linear': float(tail_linear_fit(s_cal, y[cal])(s_pool[top]).mean()) - base,
    }
    gap = {k: (v - realized) / ceiling for k, v in forecast.items()}
    return tail_index(y[tr]), forecast['reported'], realized, gap


if __name__ == '__main__':
    print(f'library {N}, train {NTRAIN}, held-out slice {NCAL}, top-{K} selection, {SEEDS} seeds')
    print(f'{"outcome shape":<22}{"tau":>6}{"forecast":>10}{"realized":>10}'
          f'{"gap reported":>14}{"gap isotonic":>14}{"gap tail-linear":>17}')
    for name, h in SHAPES.items():
        R = [one_round(h, s) for s in range(SEEDS)]
        tau = np.mean([r[0] for r in R])
        fc = np.mean([r[1] for r in R])
        re = np.mean([r[2] for r in R])
        g = {k: np.mean([r[3][k] for r in R]) for k in ('reported', 'isotonic', 'tail-linear')}
        print(f'{name:<22}{tau:>6.2f}{fc:>10.3f}{re:>10.3f}'
              f'{g["reported"]:>+14.3f}{g["isotonic"]:>+14.3f}{g["tail-linear"]:>+17.3f}')
