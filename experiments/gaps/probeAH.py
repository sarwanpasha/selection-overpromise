"""Probe AH -- assay-clustered intervals and a decision analysis, from saved forecasts.

No model is fitted here.  The script reads the per-row forecasts already written by
Probe AE (random splits, pilot size 10, which removes the fewest candidates) and Probe
AG (sequential campaign) and reports
  1. bootstrap intervals over assays, the independent unit, for the headline gaps;
  2. a go/no-go decision: a round is funded when its forecast gain reaches a target
     fraction of the achievable gain, and is a success when the realized gain does;
  3. an allocation decision across assays: with budget for a quarter of the campaigns,
     fund those with the largest forecast gain in assay standard deviations, and
     compare the realized gain of the funded set.
Recalibration cannot change a batch (Corollary 3.6), but it changes both decisions.
"""
import sys, hashlib
import numpy as np
import pandas as pd

B = 2000
LINES = []
def emit(s):
    LINES.append(s); print(s, flush=True)
g = lambda v: int(round(1000 * float(v)))


def boot(vals, stat, rng):
    vals = np.asarray(vals, float)
    n = len(vals)
    bs = np.array([stat(vals[rng.randint(0, n, n)]) for _ in range(B)])
    return g(stat(vals)), g(np.percentile(bs, 2.5)), g(np.percentile(bs, 97.5))


def boot2(a, b, stat, rng):
    a = np.asarray(a, float); b = np.asarray(b, float); n = len(a)
    idx = rng.randint(0, n, (B, n))
    bs = np.array([stat(a[i], b[i]) for i in idx])
    return g(stat(a, b)), g(np.percentile(bs, 2.5)), g(np.percentile(bs, 97.5))


def per_assay(d, keys):
    cell = d.groupby(keys + ['K'], as_index=False).median(numeric_only=True) if 'K' in d.columns else d
    return cell.groupby(keys, as_index=False).median(numeric_only=True)


def intervals(a, tag, cols, rng):
    for c in cols:
        gap = ((a['fc_' + c] - a.realized) / a.ceiling).values
        emit('AHci_%s_%s absmed %d %d %d | absmean %d %d %d | sgnmed %d %d %d | over %d %d %d' % (
            (tag, c) + boot(np.abs(gap), np.median, rng) + boot(np.abs(gap), np.mean, rng)
            + boot(gap, np.median, rng) + boot((gap > 0).astype(float), np.mean, rng)))
    x = np.abs(((a['fc_' + cols[1]] - a.realized) / a.ceiling).values)
    y = np.abs(((a['fc_' + cols[0]] - a.realized) / a.ceiling).values)
    emit('AHci_%s_win %d %d %d | reduction %d %d %d' % (
        (tag,) + boot((x < y).astype(float), np.mean, rng)
        + boot2(y, x, lambda p, q: np.median(p) - np.median(q), rng)))


def gonogo(d, tag, cols, rng):
    """Row level decisions, summarized per assay and bootstrapped over assays."""
    for theta in (0.25, 0.5, 0.75):
        succ = (d.realized >= theta * d.ceiling).astype(float)
        parts = []
        for c in cols:
            go = (d['fc_' + c] >= theta * d.ceiling).astype(float)
            t = pd.DataFrame(dict(assay=d.assay, go=go, falsego=go * (1 - succ),
                                  miss=(1 - go) * succ, right=(go == succ).astype(float)))
            a = t.groupby('assay').mean()
            parts.append('%s go %d falsego %d %d %d miss %d %d %d right %d %d %d' % (
                (c, int(round(100 * a.go.mean()))) + tuple(int(round(v / 10.0)) for v in
                boot(a.falsego.values, np.mean, rng) + boot(a.miss.values, np.mean, rng)
                + boot(a.right.values, np.mean, rng))))
        emit('AHgo_%s_%d success %d : %s' % (tag, int(100 * theta), int(round(100 * succ.mean())), ' | '.join(parts)))


def allocate(a, tag, cols, rng, frac=0.25):
    """Fund the top quarter of assays by forecast gain in assay SD units."""
    real = (a.realized / a.ysd).values
    n = len(a); k = max(1, int(round(frac * n)))
    def value(score, r):
        return float(r[np.argsort(-score)[:k]].mean())
    best = value(real, real)
    parts = []
    sc = {c: (a['fc_' + c] / a.ysd).values for c in cols}
    for c in cols:
        idx = rng.randint(0, n, (B, n))
        bs = np.array([value(sc[c][i], real[i]) / max(value(real[i], real[i]), 1e-12) for i in idx])
        rho = pd.Series(sc[c]).corr(pd.Series(real), method='spearman')
        parts.append('%s captured %d %d %d rho %d' % (c, g(value(sc[c], real) / best),
                     g(np.percentile(bs, 2.5)), g(np.percentile(bs, 97.5)), g(rho)))
    idx = rng.randint(0, n, (B, n))
    diff = np.array([(value(sc[cols[1]][i], real[i]) - value(sc[cols[0]][i], real[i])) / max(value(real[i], real[i]), 1e-12) for i in idx])
    emit('AHalloc_%s n %d k %d : %s | diff %d %d %d' % (tag, n, k, ' | '.join(parts),
         g((value(sc[cols[1]], real) - value(sc[cols[0]], real)) / best),
         g(np.percentile(diff, 2.5)), g(np.percentile(diff, 97.5))))
    # mean absolute error of the forecast of each campaign's gain, in SD units
    emit('AHallocerr_%s : %s' % (tag, ' | '.join('%s %d' % (c, g(np.median(np.abs(sc[c] - real)))) for c in cols)))


if __name__ == '__main__':
    rng = np.random.RandomState(0)
    ae = pd.read_csv(sys.argv[1])
    ae = ae[(ae['mode'] == 'rand') & (ae.m == 10) & (ae.ceiling.abs() > 1e-9)]
    cols = ['raw', 'iso']
    a = per_assay(ae, ['assay'])
    emit('AHn_static %d rows %d' % (len(a), len(ae)))
    intervals(a, 'static', cols, rng)
    gonogo(ae, 'static', cols, rng)
    allocate(a, 'static', cols, rng)
    if len(sys.argv) > 2:
        ag = pd.read_csv(sys.argv[2]); ag = ag[ag.ceiling.abs() > 1e-9]
        a2 = ag.groupby('assay', as_index=False).median(numeric_only=True)
        emit('AHn_campaign %d rows %d' % (len(a2), len(ag)))
        intervals(a2, 'campaign', cols, rng)
        gonogo(ag, 'campaign', cols, rng)
        allocate(a2, 'campaign', cols, rng)
    print('AHMD5 ' + hashlib.md5('\n'.join(LINES).encode()).hexdigest()[:8], flush=True)
    print('PROBE_AH_DONE', flush=True)
