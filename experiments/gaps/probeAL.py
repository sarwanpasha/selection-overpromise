"""Probe AL -- intervals for Table 1, Table 2 and Figure 1, from saved forecasts.

No model is fitted.  The script reads the per-row forecasts written by Probe Q (random
splits), Probe T (shifted splits) and Probe AE (guarded pilot rule) and reports, with
the assay as the resampling unit,
  Table 1   median gap, mean absolute gap and win rate against the reported score,
            each with a 95% bootstrap interval;
  Table 2   median absolute gap per split and rule with a 95% bootstrap interval;
  Figure 1  the median gap within accuracy and tail-compression strata, with the
            quartiles over the cells of each stratum.
Values are printed x1000 as (value, low, high); the last line is a checksum.
"""
import sys, os, hashlib
import numpy as np
import pandas as pd

B = 2000
LINES = []
def emit(s):
    LINES.append(s); print(s, flush=True)
g = lambda v: int(round(1000 * float(v)))


def boot(vals, stat, rng):
    vals = np.asarray(vals, float); vals = vals[np.isfinite(vals)]
    n = len(vals)
    idx = rng.randint(0, n, (B, n))
    bs = np.array([stat(vals[i]) for i in idx])
    return g(stat(vals)), g(np.percentile(bs, 2.5)), g(np.percentile(bs, 97.5))


def assay_level(d, keys):
    cell = d.groupby(keys + ['K'], as_index=False).median(numeric_only=True)
    return cell.groupby('assay', as_index=False).median(numeric_only=True)


def table1(q, rng):
    d = q[q.ceiling > 1e-9]
    a = assay_level(d, ['assay', 'frac'])
    emit('ALt1_n %d' % len(a))
    raw = ((a.fc_raw - a.realized) / a.ceiling).values
    for r in ('raw', 'lin', 'iso'):
        s = ((a['fc_' + r] - a.realized) / a.ceiling).values
        line = 'ALt1_%s med %d %d %d | meanabs %d %d %d | medabs %d %d %d' % (
            (r,) + boot(s, np.median, rng) + boot(np.abs(s), np.mean, rng) + boot(np.abs(s), np.median, rng))
        if r != 'raw':
            line += ' | win %d %d %d' % boot((np.abs(s) < np.abs(raw)).astype(float), np.mean, rng)
        emit(line)


def table2(t, ae, rng):
    d = t[t.ceiling > 1e-9]
    for mode in ('rand', 'pos', 'aa', 'low', 'multi'):
        m = d[d['mode'] == mode]
        if not len(m):
            continue
        a = assay_level(m, ['assay'])
        parts = ['ALt2_%s n %d' % (mode, len(a))]
        for r in ('raw', 'lin', 'iso', 'oracle'):
            s = np.abs(((a['fc_' + r] - a.realized) / a.ceiling).values)
            parts.append('%s %d %d %d' % ((r,) + boot(s, np.median, rng)))
        if ae is not None:
            p = ae[(ae['mode'] == mode) & (ae.m == 20) & (ae.ceiling.abs() > 1e-9)]
            if len(p):
                b = assay_level(p, ['assay'])
                s = np.abs(((b.fc_selt1 - b.realized) / b.ceiling).values)
                parts.append('pilot %d %d %d' % boot(s, np.median, rng))
        emit(' | '.join(parts))


def figure1(q):
    d = q[(q.ceiling > 1e-9) & (q.K == 20)]
    c = d.groupby(['assay', 'frac'], as_index=False).median(numeric_only=True)
    c['s'] = (c.fc_raw - c.realized) / c.ceiling
    emit('ALf1_cells %d' % len(c))
    def strata(col, edges, tag):
        for lo, hi in zip(edges[:-1], edges[1:]):
            v = c.s[(c[col] >= lo) & (c[col] < hi)].dropna().values
            if len(v) < 3:
                emit('ALf1_%s %d %d n %d' % (tag, g(lo), g(hi), len(v))); continue
            emit('ALf1_%s %d %d n %d med %d q25 %d q75 %d under %d' % (
                tag, g(lo), g(hi), len(v), g(np.median(v)), g(np.percentile(v, 25)),
                g(np.percentile(v, 75)), round(100 * float((v < 0).mean()))))
    strata('spearman', [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001], 'rho')
    strata('tau', [0.0, 0.60, 0.75, 0.90, 1.05, 1.40, 99.0], 'tau')


if __name__ == '__main__':
    dq = sys.argv[1] if len(sys.argv) > 1 else 'probeQ.csv'
    dt = sys.argv[2] if len(sys.argv) > 2 else 'probeT.csv'
    da = sys.argv[3] if len(sys.argv) > 3 else 'probeAE.csv'
    rng = np.random.RandomState(0)
    q = pd.read_csv(dq)
    table1(q, rng)
    figure1(q)
    t = pd.read_csv(dt)
    ae = pd.read_csv(da) if os.path.exists(da) else None
    table2(t, ae, rng)
    emit('ALMD5 ' + hashlib.md5('\n'.join(LINES).encode()).hexdigest()[:8])
    open('probeAL_report.txt', 'w').write('\n'.join(LINES) + '\n')
    print('PROBE_AL_DONE', flush=True)
