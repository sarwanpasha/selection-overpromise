"""Synthetic check of guarded pilot-validated selection: level shift, shape change, no shift."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from probeAE import forecasts, METHODS

def iso_fit(x, y):
    ir = IsotonicRegression(out_of_bounds='clip').fit(np.asarray(x, float), np.asarray(y, float))
    return lambda v: ir.predict(np.asarray(v, float))

def trial(rng, kind, m, K=20, ncal=300, ncand=600):
    f = lambda s: np.tanh(1.5 * s)
    h = {'none': f, 'level': lambda s: 0.6 + f(s), 'shape': lambda s: 0.8 * s,
         'flat': lambda s: 0.7 + 0 * s}[kind]
    sc = rng.normal(size=ncal); yc = f(sc) + 0.5 * rng.normal(size=ncal)
    st = rng.normal(size=ncand); yt = h(st) + 0.5 * rng.normal(size=ncand)
    perm = rng.permutation(ncand); pil, ev = perm[:m], perm[m:]
    fc, a, b = forecasts(iso_fit, sc, yc, st[pil], yt[pil], st[ev], yt[ev], rng)
    top = np.argsort(-st[ev])[:K]
    truth = h(st[ev][top]).mean()
    return {k: abs(np.mean(fc[k][top]) - truth) for k in METHODS}

rng = np.random.RandomState(0)
for kind in ('none', 'level', 'shape', 'flat'):
    for m in (10, 40, 80):
        r = [trial(rng, kind, m) for _ in range(200)]
        print('%-5s m=%2d ' % (kind, m) + ' '.join('%s %.3f' % (k, np.median([x[k] for x in r])) for k in METHODS))
