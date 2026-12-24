"""Probe AF -- closing the per-split gap, with the choice of variant made on held-out assays.

Probe AE's guarded rule beats the reported score everywhere and every fixed forecast
pooled over splits, but on single shifted splits the isotonic fit on the pilot alone
is sometimes better: the one-standard-error guard holds on to calibration isotonic too
long when the pilot is small.  Several ways of using the same held-out pilot errors
are recorded here:
  g000, g050, g100   switch from calibration isotonic when the best alternative wins
                     by more than 0, 0.5 or 1 standard errors (g100 is Probe AE's rule)
  stack              convex combination of the six forecasts minimizing held-out error
  stackg             the stack unless calibration isotonic is within one standard error
Because these are variants tried on the same splits, the report divides the assays in
two by a hash of their names.  The variant is chosen on the development half and every
comparison is then reported on the test half only.
"""
import os, sys, json, glob, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probeAD as base
from probeAD import MEMBERS, PILOTS, member_predict, folds
from probeAC import MODES

VARIANTS = ('g000', 'g050', 'g100', 'stack', 'stackg')
METHODS  = MEMBERS + VARIANTS + ('oracle',)
OUT      = os.environ.get('PROBEAF_OUT', 'probeAF.csv')
WORKERS  = int(os.environ.get('PROBEAF_WORKERS', '8'))
DEFAULT  = 'iso'


def is_dev(name):
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 2 == 0


def convex_weights(P, y, w):
    """Non-negative weights summing to one that minimize the weighted squared error."""
    from scipy.optimize import nnls
    r = np.sqrt(np.maximum(w, 0.0))[:, None]
    big = 1e3 * max(float(np.abs(P).max()), float(np.abs(y).max()), 1.0)
    A = np.vstack([r * P, big * np.ones((1, P.shape[1]))])
    b = np.concatenate([r[:, 0] * y, [big]])
    try:
        x, _ = nnls(A, b, maxiter=2000)
    except Exception:
        x = np.zeros(P.shape[1])
    s = float(x.sum())
    if not np.isfinite(s) or s <= 0:
        x = np.zeros(P.shape[1]); x[MEMBERS.index(DEFAULT)] = 1.0; s = 1.0
    return x / s


def forecasts(iso_fit, pc, yc, sp, yp, se, ye, rng):
    try:
        g_cal = iso_fit(pc, yc); g_cal(np.asarray(pc[:2], float))
    except Exception:
        g_cal = lambda v: np.asarray(v, float)
    out = {k: member_predict(iso_fit, k, pc, yc, g_cal, sp, yp, se) for k in MEMBERS}
    m = len(yp)
    ho_pred = {k: np.zeros(m) for k in MEMBERS}
    for ho in folds(m, rng):
        tr = np.setdiff1d(np.arange(m), ho)
        for k in MEMBERS:
            ho_pred[k][ho] = member_predict(iso_fit, k, pc, yc, g_cal, sp[tr], yp[tr], sp[ho])
    err = {k: (yp - ho_pred[k]) ** 2 for k in MEMBERS}
    allsc = np.concatenate([sp, se])
    w = (np.searchsorted(np.sort(allsc), sp, side='right') / float(len(allsc))) ** 2
    sw = max(float(w.sum()), 1e-12)
    score = {k: float((w * err[k]).sum() / sw) for k in MEMBERS}
    best = min(MEMBERS, key=lambda k: score[k])

    def beats_default(e_alt, c):
        d = w * (err[DEFAULT] - e_alt) * (m / sw)
        se_d = float(d.std(ddof=1)) / np.sqrt(m) if m > 1 else np.inf
        return float(d.mean()) > c * se_d

    for c, tag in ((0.0, 'g000'), (0.5, 'g050'), (1.0, 'g100')):
        out[tag] = out[best] if (best != DEFAULT and beats_default(err[best], c)) else out[DEFAULT]
    P = np.column_stack([ho_pred[k] for k in MEMBERS])
    wt = convex_weights(P, yp, w)
    stack_full = sum(wt[i] * out[k] for i, k in enumerate(MEMBERS))
    out['stack'] = stack_full
    e_stack = (yp - P @ wt) ** 2
    out['stackg'] = stack_full if beats_default(e_stack, 1.0) else out[DEFAULT]
    try:
        go = iso_fit(se, ye); v = np.asarray(go(se), float)
        out['oracle'] = np.where(np.isfinite(v), v, se)
    except Exception:
        out['oracle'] = np.asarray(ye, float)
    return out, best, MEMBERS[int(np.argmax(wt))]


def report(df):
    from scipy.stats import wilcoxon
    d = df[df.ceiling.abs() > 1e-9].copy()
    d['dev'] = d.assay.map(is_dev)
    def med(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return int(round(1000 * float(np.median(v)))) if len(v) else -1
    def mean(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return int(round(1000 * float(v.mean()))) if len(v) else -1
    def errs(sl, keys):
        cell = sl.groupby(keys + ['K'], as_index=False).median(numeric_only=True)
        a = cell.groupby(keys, as_index=False).median(numeric_only=True)
        return a, {k: ((a['fc_' + k] - a.realized) / a.ceiling).abs() for k in METHODS}
    def versus(err, rule, others):
        parts = []
        for o in others:
            x, y = err[rule], err[o]
            ok = x.notna() & y.notna()
            if ok.sum() == 0:
                parts.append('%s na' % o); continue
            win = int(round(100 * float((x[ok] < y[ok]).mean())))
            los = int(round(100 * float((x[ok] > y[ok]).mean())))
            try:    p = float(wilcoxon(x[ok], y[ok]).pvalue)
            except Exception: p = 1.0
            if not np.isfinite(p): p = 1.0
            parts.append('%s %d/%d %d' % (o, win, los, int(np.floor(np.log10(max(p, 1e-300))))))
        return ' | '.join(parts)
    print('ORDER ' + ' '.join(METHODS), flush=True)
    print('AFassays dev %d test %d' % (d[d.dev].assay.nunique(), d[~d.dev].assay.nunique()), flush=True)
    # choose the variant on the development half: lowest pooled mean rank over pilot sizes
    devscore = {v: [] for v in VARIANTS}
    for m in PILOTS:
        a, err = errs(d[d.dev & (d.m == m)], ['assay', 'mode'])
        print('AFdev_%d n %d : %s' % (m, len(a), ' '.join(str(med(err[k])) for k in METHODS)), flush=True)
        print('AFdevmean_%d : %s' % (m, ' '.join(str(mean(err[k])) for k in METHODS)), flush=True)
        for v in VARIANTS:
            devscore[v].append(float(np.nanmedian(err[v])))
    chosen = min(VARIANTS, key=lambda v: float(np.mean(devscore[v])))
    print('AFchosen %s : %s' % (chosen, ' '.join('%s %d' % (v, round(1000 * np.mean(devscore[v]))) for v in VARIANTS)), flush=True)
    t = d[~d.dev]
    for m in PILOTS:
        a, err = errs(t[t.m == m], ['assay', 'mode'])
        print('AFtest_%d n %d : %s' % (m, len(a), ' '.join(str(med(err[k])) for k in METHODS)), flush=True)
        print('AFtestmean_%d : %s' % (m, ' '.join(str(mean(err[k])) for k in METHODS)), flush=True)
        print('AFtestwin_%d : %s' % (m, versus(err, chosen, MEMBERS + ('g100',))), flush=True)
    for mode in MODES:
        for m in PILOTS:
            sl = t[(t['mode'] == mode) & (t.m == m)]
            if not len(sl):
                continue
            a, err = errs(sl, ['assay'])
            print('AFsplit_%s_%d n %d : %s' % (mode, m, len(a), ' '.join(str(med(err[k])) for k in METHODS)), flush=True)
            print('AFsplitwin_%s_%d : %s' % (mode, m, versus(err, chosen, MEMBERS + ('g100',))), flush=True)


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
    print('probeAF %d files, %d workers; resuming %d, todo %d' % (len(files), WORKERS, len(done), len(todo)), flush=True)
    nrows = 0
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(base.run_assay, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush(); nrows += len(rows)
            if i % 20 == 0 or i == len(todo):
                print('  probeAF %d/%d done, %d rows' % (i, len(todo), nrows), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AF ===', flush=True)
    try:
        report(df)
    except Exception as e:
        import traceback; traceback.print_exc()
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AF_DONE', flush=True)
