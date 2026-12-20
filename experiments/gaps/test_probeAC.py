"""Synthetic check of the pilot transfer rule: calibration and candidates share the
shape of the conditional mean but differ by an offset and a slope."""
import numpy as np
from sklearn.isotonic import IsotonicRegression
from probeAC import forecasts, METHODS

def iso_fit(x, y):
    ir = IsotonicRegression(out_of_bounds='clip').fit(np.asarray(x, float), np.asarray(y, float))
    return lambda v: ir.predict(np.asarray(v, float))

def trial(rng, delta, slope, m, K=20, ncal=300, ncand=600):
    f = lambda s: np.tanh(1.5 * s)                      # saturating conditional mean
    sc = rng.normal(size=ncal); yc = f(sc) + 0.5 * rng.normal(size=ncal)
    st = rng.normal(size=ncand); yt = delta + slope * f(st) + 0.5 * rng.normal(size=ncand)
    perm = rng.permutation(ncand); pil, ev = perm[:m], perm[m:]
    fc = forecasts(iso_fit, sc, yc, st[pil], yt[pil], st[ev], yt[ev])
    top = np.argsort(-st[ev])[:K]
    truth = delta + slope * f(st[ev][top]).mean()
    return {k: abs(np.mean(fc[k][top]) - truth) for k in METHODS}

rng = np.random.RandomState(0)
for delta, slope in ((0.0, 1.0), (0.5, 1.0), (-0.5, 1.0), (0.3, 0.6), (0.0, 1.5)):
    for m in (0, 10, 20, 40, 80):
        r = [trial(rng, delta, slope, m) for _ in range(300)]
        med = {k: np.nanmedian([x[k] for x in r]) for k in METHODS}
        print('d=%+.1f b=%.1f m=%2d ' % (delta, slope, m) + ' '.join('%s %.3f' % (k, med[k]) for k in METHODS))
