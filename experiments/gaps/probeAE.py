"""Probe AE -- pilot-validated recalibration with a one-standard-error rule.

Probe AD chose among six forecasts by held-out error on the pilot.  It beat the
reported score on every split but lost to calibration isotonic on random splits, where
isotonic is the right answer and any switch away from it is selection noise.

Here calibration isotonic is the default, as Proposition 3.2 prescribes when the
calibration slice is exchangeable with the candidates.  The rule leaves it only when
the best alternative beats it on the pilot by more than one standard error of the
paired difference in held-out error.
  sel1   unweighted held-out error
  selt1  held-out error weighted by the squared score percentile of each pilot point
  selt   the unguarded weighted rule of Probe AD, for comparison
"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probeAD as base
from probeAD import MEMBERS, PILOTS, member_predict, folds
from probeAC import MODES

METHODS = MEMBERS + ('selt', 'sel1', 'selt1', 'oracle')
OUT     = os.environ.get('PROBEAE_OUT', 'probeAE.csv')
WORKERS = int(os.environ.get('PROBEAE_WORKERS', '8'))
DEFAULT = 'iso'


def guarded(err, w):
    """Default unless the best alternative is better by more than one standard error."""
    m = len(w)
    sw = max(float(w.sum()), 1e-12)
    score = {k: float((w * err[k]).sum() / sw) for k in MEMBERS}
    best = min(MEMBERS, key=lambda k: score[k])
    if best == DEFAULT:
        return DEFAULT, best
    d = w * (err[DEFAULT] - err[best]) * (m / sw)       # per-point weighted difference
    se = float(d.std(ddof=1)) / np.sqrt(m) if m > 1 else np.inf
    return (best if float(d.mean()) > se else DEFAULT), best


def forecasts(iso_fit, pc, yc, sp, yp, se, ye, rng):
    try:
        g_cal = iso_fit(pc, yc); g_cal(np.asarray(pc[:2], float))
    except Exception:
        g_cal = lambda v: np.asarray(v, float)
    out = {k: member_predict(iso_fit, k, pc, yc, g_cal, sp, yp, se) for k in MEMBERS}
    m = len(yp)
    err = {k: np.zeros(m) for k in MEMBERS}
    for ho in folds(m, rng):
        tr = np.setdiff1d(np.arange(m), ho)
        for k in MEMBERS:
            p = member_predict(iso_fit, k, pc, yc, g_cal, sp[tr], yp[tr], sp[ho])
            err[k][ho] = (yp[ho] - p) ** 2
    allsc = np.concatenate([sp, se])
    pct = np.searchsorted(np.sort(allsc), sp, side='right') / float(len(allsc))
    a1, _ = guarded(err, np.ones(m))
    b1, b = guarded(err, pct ** 2)
    out['selt'], out['sel1'], out['selt1'] = out[b], out[a1], out[b1]
    try:
        go = iso_fit(se, ye); v = np.asarray(go(se), float)
        out['oracle'] = np.where(np.isfinite(v), v, se)
    except Exception:
        out['oracle'] = np.asarray(ye, float)
    return out, a1, b1


def report(df):
    from scipy.stats import wilcoxon
    d = df[df.ceiling.abs() > 1e-9].copy()
    def g(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return int(round(1000 * float(np.median(v)))) if len(v) else -1
    def gm(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return int(round(1000 * float(v.mean()))) if len(v) else -1
    print('ORDER ' + ' '.join(METHODS), flush=True)
    def wins(err, rule):
        parts = []
        for other in MEMBERS + ('selt',):
            x, y = err[rule], err[other]
            ok = x.notna() & y.notna()
            if ok.sum() == 0:
                parts.append('%s na' % other); continue
            win = int(round(100 * float((x[ok] < y[ok]).mean())))
            tie = int(round(100 * float((x[ok] == y[ok]).mean())))
            try:    p = float(wilcoxon(x[ok], y[ok]).pvalue)
            except Exception: p = 1.0
            if not np.isfinite(p): p = 1.0
            parts.append('%s %d/%d %d' % (other, win, tie, int(np.floor(np.log10(max(p, 1e-300))))))
        return ' | '.join(parts)
    for mode in MODES:
        for m in PILOTS:
            sl = d[(d['mode'] == mode) & (d.m == m)]
            if not len(sl):
                continue
            cell = sl.groupby(['assay', 'K'], as_index=False).median(numeric_only=True)
            a = cell.groupby('assay', as_index=False).median(numeric_only=True)
            err = {k: ((a['fc_' + k] - a.realized) / a.ceiling).abs() for k in METHODS}
            print('AEabs_%s_%d n %d : %s' % (mode, m, len(a), ' '.join(str(g(err[k])) for k in METHODS)), flush=True)
            print('AEwin_%s_%d : %s' % (mode, m, wins(err, 'selt1')), flush=True)
            vc = sl['pickt'].value_counts(normalize=True)
            print('AEpick_%s_%d : %s' % (mode, m, ' '.join('%s %d' % (k, round(100 * vc.get(k, 0))) for k in MEMBERS)), flush=True)
    for m in PILOTS:
        sl = d[d.m == m]
        cell = sl.groupby(['assay', 'mode', 'K'], as_index=False).median(numeric_only=True)
        a = cell.groupby(['assay', 'mode'], as_index=False).median(numeric_only=True)
        err = {k: ((a['fc_' + k] - a.realized) / a.ceiling).abs() for k in METHODS}
        print('AEpool_%d n %d : %s' % (m, len(a), ' '.join(str(g(err[k])) for k in METHODS)), flush=True)
        print('AEpoolmean_%d : %s' % (m, ' '.join(str(gm(err[k])) for k in METHODS)), flush=True)
        print('AEpoolwin_%d : %s' % (m, wins(err, 'selt1')), flush=True)


if __name__ == '__main__':
    import pandas as pd
    from multiprocessing import Pool
    base.forecasts = forecasts
    base.METHODS = METHODS
    dpath = sys.argv[1]
    files = sorted(glob.glob(os.path.join(dpath, '*.csv')))
    JL = os.path.splitext(OUT)[0] + '_rows.jsonl'
    done = set()
    if os.path.exists(JL):
        for line in open(JL):
            try: done.add(json.loads(line)['assay'])
            except Exception: pass
    todo = [f for f in files if os.path.basename(f) not in done]
    print('probeAE %d files, %d workers; resuming %d, todo %d' % (len(files), WORKERS, len(done), len(todo)), flush=True)
    nrows = 0
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(base.run_assay, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush(); nrows += len(rows)
            if i % 20 == 0 or i == len(todo):
                print('  probeAE %d/%d done, %d rows' % (i, len(todo), nrows), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AE ===', flush=True)
    try:
        report(df)
    except Exception as e:
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AE_DONE', flush=True)
