"""Probe AT -- what the pilot buys at equal budget, standard calibration baselines,
cross-fitted calibration slices, and a locked holdout.

Four questions, one pass over the assays.

1. Equal budget.  A pilot of m measurements buys a forecast.  The same m measurements
   could instead be added to the training set, the surrogate refitted and the batch
   reselected.  Both arms are run with identical total measurement cost and compared
   on forecast error and on the value of the batch they deliver.  The trivial baseline
   that forecasts the batch by the pilot's own mean is included.

2. Standard recalibration baselines at the same budget as isotonic and tail-linear:
   Platt scaling, beta calibration, local linear regression, and linear quantile
   (median) regression, all fitted on the same calibration slice.

3. Cross-fitted calibration.  The calibration slice is the last 30% of the shuffled
   training set.  The cross-fitted variant pools out-of-fold scores from a 5-fold
   split of the whole training set, so no ordering is involved and the surrogate that
   is deployed is fitted on all of it.

4. Locked holdout.  Assays are split into a development half and a locked half by the
   md5 of the assay name.  The knot quantile and the estimator are chosen on the
   development half alone; the locked half is scored once with that frozen choice.

Usage: probeAT.py <assay_dir> [budget|baselines|crossfit|all]
       probeAT.py report <csv>
"""
import os, sys, glob, json, hashlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probeAC import linfit, CALIB, TRFRAC
from probeAD import member_predict, folds
from probeAQ import taillin, guarded, load_assay, G_TL

WORKERS = int(os.environ.get('PROBEAT_WORKERS', '8'))
SEEDS = int(os.environ.get('PROBEAT_SEEDS', '5'))
KS_LIST = (10, 20, 50)
PILOTS = (5, 10, 20, 40, 80)
MODES = ('rand', 'low')
KNOTS = (0.5, 0.6, 0.7, 0.8, 0.9)
BASE = ('raw', 'lin', 'iso', 'tl', 'platt', 'beta', 'loclin', 'qreg')
CF = ('cf_iso', 'cf_tl')
OUT = os.environ.get('PROBEAT_OUT', 'probeAT.csv')


def devhalf(name):
    """Stable development/locked split of the assays by name."""
    return int(hashlib.md5(name.encode()).hexdigest(), 16) % 2 == 0


def _minmax(y):
    lo, hi = float(np.min(y)), float(np.max(y))
    if hi - lo < 1e-12:
        return None
    return lo, hi


def platt_fit(x, y):
    """Platt scaling: a sigmoid in the score, least squares on the rescaled outcome."""
    from scipy.optimize import curve_fit
    mm = _minmax(y)
    if mm is None:
        return linfit(x, y)
    lo, hi = mm
    t = (np.asarray(y, float) - lo) / (hi - lo)
    xs = (np.asarray(x, float) - x.mean()) / (x.std() + 1e-12)
    f = lambda v, a, b: 1.0 / (1.0 + np.exp(-np.clip(a * v + b, -30, 30)))
    try:
        p, _ = curve_fit(f, xs, t, p0=[1.0, 0.0], maxfev=20000)
    except Exception:
        return linfit(x, y)
    return lambda v: lo + (hi - lo) * f((np.asarray(v, float) - x.mean()) / (x.std() + 1e-12), *p)


def beta_fit(x, y):
    """Beta calibration: a sigmoid in log s and log (1 - s) on the rescaled score."""
    from scipy.optimize import curve_fit
    mm = _minmax(y)
    mx = _minmax(x)
    if mm is None or mx is None:
        return linfit(x, y)
    lo, hi = mm
    xlo, xhi = mx
    t = (np.asarray(y, float) - lo) / (hi - lo)

    def s01(v):
        return np.clip((np.asarray(v, float) - xlo) / (xhi - xlo), 1e-4, 1 - 1e-4)

    def f(v, a, b, c):
        s = s01(v)
        z = a * np.log(s) - b * np.log(1 - s) + c
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
    try:
        p, _ = curve_fit(f, np.asarray(x, float), t, p0=[1.0, 1.0, 0.0], maxfev=20000)
    except Exception:
        return linfit(x, y)
    return lambda v: lo + (hi - lo) * f(v, *p)


def loclin_fit(x, y):
    """Local linear (Nadaraya-Watson with a local slope), Gaussian kernel, plug-in bandwidth."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    n = len(x); sd = float(x.std())
    if n < 10 or sd < 1e-12:
        return linfit(x, y)
    h = 1.06 * sd * n ** (-0.2)
    o = np.argsort(x); xs, ys = x[o], y[o]

    def g(v):
        v = np.atleast_1d(np.asarray(v, float))
        out = np.empty(len(v))
        for i, q in enumerate(v):
            w = np.exp(-0.5 * ((xs - q) / h) ** 2)
            sw = w.sum()
            if sw < 1e-9:
                j = int(np.clip(np.searchsorted(xs, q), 0, n - 1))
                out[i] = ys[j]; continue
            dx = xs - q
            s1 = float((w * dx).sum()); s2 = float((w * dx * dx).sum())
            den = sw * s2 - s1 * s1
            if abs(den) < 1e-12:
                out[i] = float((w * ys).sum() / sw); continue
            a = float((w * ys).sum()); b = float((w * dx * ys).sum())
            out[i] = (s2 * a - s1 * b) / den
        return out
    return g


def qreg_fit(x, y, tau=0.5, iters=60):
    """Linear quantile regression at `tau` by iteratively reweighted least squares."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    A = np.c_[np.ones(len(x)), x]
    try:
        beta = np.linalg.lstsq(A, y, rcond=None)[0]
    except Exception:
        return linfit(x, y)
    for _ in range(iters):
        r = y - A @ beta
        w = np.where(r >= 0, tau, 1 - tau) / np.maximum(np.abs(r), 1e-4)
        W = A * w[:, None]
        try:
            nb = np.linalg.solve(A.T @ W, A.T @ (w * y))
        except Exception:
            break
        if not np.isfinite(nb).all():
            break
        if np.max(np.abs(nb - beta)) < 1e-9:
            beta = nb; break
        beta = nb
    return lambda v: beta[0] + beta[1] * np.asarray(v, float)


def fit_all(iso_fit, pc, yc, knot=0.8):
    """Every calibration map, fitted on the same slice."""
    pc = np.asarray(pc, float); yc = np.asarray(yc, float)

    def guard(fn):
        try:
            g = fn()
            g(pc[:2])
        except Exception:
            return lambda v: np.asarray(v, float)

        def safe(v, g=g):
            q = np.asarray(v, float)
            try:
                r = np.asarray(g(q), float)
            except Exception:
                return q
            return np.where(np.isfinite(r), r, q)
        return safe
    g_iso = guard(lambda: iso_fit(pc, yc))
    out = {'raw': lambda v: np.asarray(v, float),
           'lin': guard(lambda: linfit(pc, yc)),
           'iso': g_iso,
           'tl': guard(lambda: taillin_k(pc, yc, iso_fit, knot)),
           'platt': guard(lambda: platt_fit(pc, yc)),
           'beta': guard(lambda: beta_fit(pc, yc)),
           'loclin': guard(lambda: loclin_fit(pc, yc)),
           'qreg': guard(lambda: qreg_fit(pc, yc))}
    return out


def taillin_k(x, y, iso_fit, knot=0.8):
    x = np.asarray(x, float); y = np.asarray(y, float)
    g = iso_fit(x, y); thr = np.quantile(x, knot); m = x >= thr
    if m.sum() < 8 or np.ptp(x[m]) < 1e-12:
        return g
    t = linfit(x[m], y[m])
    return lambda v: np.where(np.asarray(v, float) >= thr, t(v), g(v))


KIND = {}
def run_one(f):
    try:
        return _run(f)
    except Exception as e:
        print('FAILED', os.path.basename(f), type(e).__name__, e, flush=True)
        return []


def _run(f):
    from probeE import ridge_fit, predict
    from probeH import tail_index, iso_fit
    name = os.path.basename(f)
    L = load_assay(f)
    if L is None:
        return []
    Xall, yall, groups = L
    if len(yall) < 200 or yall.std() < 1e-9:
        return []
    nsub = np.array([len(g) for g in groups])
    si = np.where(nsub == 1)[0]
    if len(si) < 300:
        return []
    tau = tail_index(yall); dev = devhalf(name); out = []

    def fitpred(idx_fit, idx_at):
        w, ym, mu, lam, A_inv, s2 = ridge_fit(Xall[idx_fit], yall[idx_fit])
        p, _ = predict(Xall[idx_at], w, ym, mu, A_inv, s2)
        return np.asarray(p, float)

    for mode in MODES:
        for seed in range(SEEDS):
            try:
                rng = np.random.RandomState(1000 * seed + 11)
                if mode == 'rand':
                    o = si.copy(); rng.shuffle(o)
                    cut = int(round(TRFRAC * len(o))); tr, te = o[:cut], o[cut:]
                else:
                    o = si[np.argsort(yall[si])]; cut = int(round(0.6 * len(o)))
                    tr, te = o[:cut].copy(), o[cut:].copy(); rng.shuffle(tr)
                if len(tr) < 150 or len(te) < 200:
                    continue
                ncal = max(50, int(round(CALIB * len(tr))))
                if len(tr) - ncal < 80:
                    continue
                fit_i, cal_i = tr[:-ncal], tr[-ncal:]
                yf, yc = yall[fit_i], yall[cal_i]
                if yf.std() < 1e-9 or yc.std() < 1e-9:
                    continue
                pc = fitpred(fit_i, cal_i); pt = fitpred(fit_i, te)
                yte = yall[te]
                if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                    continue
                base = float(np.median(yf))
                ysort_te = np.sort(yte)

                # ---- 2. baselines and 1-knot sweep, no pilot ----
                maps = fit_all(iso_fit, pc, yc)
                knotmaps = {('k%d' % int(100 * q)): taillin_k(pc, yc, iso_fit, q) for q in KNOTS}
                # ---- 3. cross-fitted calibration slice ----
                cfp = np.full(len(tr), np.nan)
                fold = rng.permutation(len(tr)) % 5
                for k in range(5):
                    ho = np.where(fold == k)[0]; tri = np.where(fold != k)[0]
                    if len(tri) < 100 or len(ho) < 10:
                        continue
                    cfp[ho] = fitpred(tr[tri], tr[ho])
                okc = np.isfinite(cfp)
                pt_full = fitpred(tr, te) if okc.sum() >= 100 else None
                for K in KS_LIST:
                    if K > len(yte) // 2:
                        continue
                    ceiling = float(ysort_te[-K:].mean() - base)
                    if abs(ceiling) < 1e-9:
                        continue
                    top = np.argsort(-pt)[:K]
                    row = dict(assay=name, mode=mode, seed=seed, K=K, m=0, tau=tau, dev=int(dev),
                               arm='base', ceiling=ceiling,
                               realized=float(yte[top].mean() - base),
                               cap=float(yte[top].mean() - base) / ceiling)
                    for k, g in maps.items():
                        row['g_' + k] = float(np.mean(g(pt[top])) - yte[top].mean()) / ceiling
                    for k, g in knotmaps.items():
                        v = np.asarray(g(pt[top]), float)
                        v = np.where(np.isfinite(v), v, pt[top])
                        row['g_' + k] = float(v.mean() - yte[top].mean()) / ceiling
                    if pt_full is not None:
                        cm = {'cf_iso': iso_fit(cfp[okc], yall[tr][okc]),
                              'cf_tl': taillin_k(cfp[okc], yall[tr][okc], iso_fit, 0.8)}
                        topf = np.argsort(-pt_full)[:K]
                        cf_ceiling = ceiling
                        for k, g in cm.items():
                            v = np.asarray(g(pt_full[topf]), float)
                            v = np.where(np.isfinite(v), v, pt_full[topf])
                            row['g_' + k] = float(v.mean() - yte[topf].mean()) / cf_ceiling
                        row['cf_realized'] = float(yte[topf].mean() - base)
                    out.append(row)

                # ---- 1. equal budget: forecast arm against refit-and-reselect arm ----
                perm = np.random.RandomState(7919 * seed + 3).permutation(len(te))
                for m in PILOTS:
                    if len(te) - m < 200:
                        continue
                    pil, ev = perm[:m], perm[m:]
                    sp, yp = pt[pil], yte[pil]
                    pe, ye = pt[ev], yte[ev]
                    # forecast arm: pilot only informs the forecast
                    err = {k: (yp - np.asarray(maps[k](sp), float)) ** 2 for k in ('raw', 'iso', 'tl')}
                    pm = {}
                    for k in ('tr_aff', 'pil_lin', 'pil_iso', 'pool'):
                        pm[k] = member_predict(iso_fit, k, pc, yc, maps['iso'], sp, yp, pe)
                        err[k] = np.zeros(m)
                    for ho in folds(m, np.random.RandomState(31 * seed + m)):
                        tri = np.setdiff1d(np.arange(m), ho)
                        for k in ('tr_aff', 'pil_lin', 'pil_iso', 'pool'):
                            q = member_predict(iso_fit, k, pc, yc, maps['iso'], sp[tri], yp[tri], sp[ho])
                            err[k][ho] = (yp[ho] - q) ** 2
                    allsc = np.concatenate([sp, pe])
                    wq = (np.searchsorted(np.sort(allsc), sp, side='right') / float(len(allsc))) ** 2
                    pick = guarded(err, wq, G_TL, 'tl')
                    gtl = pm[pick] if pick in pm else np.asarray(maps[pick](pe), float)
                    # refit arm: the same m measurements join the training set
                    tr2 = np.concatenate([fit_i, te[pil]])
                    p2c = fitpred(tr2, cal_i); p2e = fitpred(tr2, te[ev])
                    maps2 = fit_all(iso_fit, p2c, yc)
                    for K in KS_LIST:
                        if K > len(ye) // 2:
                            continue
                        ceiling = float(np.sort(ye)[-K:].mean() - base)
                        if abs(ceiling) < 1e-9:
                            continue
                        t1 = np.argsort(-pe)[:K]; t2 = np.argsort(-p2e)[:K]
                        row = dict(assay=name, mode=mode, seed=seed, K=K, m=m, tau=tau, dev=int(dev),
                                   arm='budget', ceiling=ceiling,
                                   realized=float(ye[t1].mean() - base),
                                   cap=float(ye[t1].mean() - base) / ceiling,
                                   cap_refit=float(ye[t2].mean() - base) / ceiling,
                                   g_fore_raw=float(pe[t1].mean() - ye[t1].mean()) / ceiling,
                                   g_fore_tl=float(np.mean(np.asarray(maps['tl'](pe[t1]), float)) - ye[t1].mean()) / ceiling,
                                   g_fore_gtl=float(np.mean(gtl[t1]) - ye[t1].mean()) / ceiling,
                                   g_pilmean=float(np.mean(yp) - ye[t1].mean()) / ceiling,
                                   g_refit_raw=float(p2e[t2].mean() - ye[t2].mean()) / ceiling,
                                   g_refit_tl=float(np.mean(np.asarray(maps2['tl'](p2e[t2]), float)) - ye[t2].mean()) / ceiling)
                        out.append(row)
            except Exception as e:
                print('  fit-fail', name, mode, seed, type(e).__name__, e, flush=True)
    return out


def report(df):
    import pandas as pd
    L = []
    def emit(s):
        L.append(s); print(s, flush=True)
    g = lambda v: int(round(1000 * float(v)))
    pc = lambda b: int(round(100 * float(np.mean(b))))
    b = df[df.arm == 'base']
    for mode in MODES:
        d = b[b['mode'] == mode]
        if not len(d):
            continue
        s = d.groupby('assay').median(numeric_only=True)
        cols = [c for c in ('g_raw', 'g_lin', 'g_iso', 'g_tl', 'g_platt', 'g_beta', 'g_loclin', 'g_qreg') if c in s]
        emit('ATbase %s n %d | %s' % (mode, len(s), ' | '.join(
            '%s %d %d %d' % (c[2:], g(s[c].abs().median()), g(s[c].median()), pc(s[c].abs() < s.g_raw.abs()))
            for c in cols)))
        emit('ATtlwin %s | %s' % (mode, ' | '.join(
            '%s %d' % (c[2:], pc(s.g_tl.abs() < s[c].abs())) for c in cols if c != 'g_tl')))
        if 'g_cf_tl' in s:
            cfs = s.dropna(subset=['g_cf_tl'])
            emit('ATcrossfit %s n %d | iso %d %d | tl %d %d | cf_iso %d %d | cf_tl %d %d | cftlwin %d' % (
                mode, len(cfs), g(cfs.g_iso.abs().median()), g(cfs.g_iso.median()),
                g(cfs.g_tl.abs().median()), g(cfs.g_tl.median()),
                g(cfs.g_cf_iso.abs().median()), g(cfs.g_cf_iso.median()),
                g(cfs.g_cf_tl.abs().median()), g(cfs.g_cf_tl.median()),
                pc(cfs.g_cf_tl.abs() < cfs.g_tl.abs())))
    # locked holdout: knot and estimator chosen on the development half
    kcols = ['g_k%d' % int(100 * q) for q in KNOTS]
    d = b[b['mode'] == 'rand']
    if len(d) and all(c in d for c in kcols):
        s = d.groupby(['assay', 'dev']).median(numeric_only=True).reset_index()
        dv, lk = s[s.dev == 1], s[s.dev == 0]
        emit('ATknotdev n %d | %s' % (len(dv), ' | '.join(
            '%s %d' % (c[3:], g(dv[c].abs().median())) for c in kcols)))
        best = min(kcols, key=lambda c: float(dv[c].abs().median()))
        cand = {'iso': 'g_iso', 'tl': best, 'lin': 'g_lin', 'platt': 'g_platt',
                'beta': 'g_beta', 'loclin': 'g_loclin', 'qreg': 'g_qreg'}
        pick = min(cand, key=lambda k: float(dv[cand[k]].abs().median()))
        emit('ATlocked frozen knot %s estimator %s | dev n %d locked n %d | raw %d | frozen %d %d | win %d | iso %d' % (
            best[3:], pick, len(dv), len(lk), g(lk.g_raw.abs().median()),
            g(lk[cand[pick]].abs().median()), g(lk[cand[pick]].median()),
            pc(lk[cand[pick]].abs() < lk.g_raw.abs()), g(lk.g_iso.abs().median())))
        emit('ATlockedall | %s' % ' | '.join(
            '%s %d' % (k, g(lk[cand[k]].abs().median())) for k in cand))
    # equal budget
    u = df[df.arm == 'budget']
    for mode in MODES:
        for m in PILOTS:
            d = u[(u['mode'] == mode) & (u.m == m)]
            if not len(d):
                continue
            s = d.groupby('assay').median(numeric_only=True)
            emit('ATbudget %s m %d n %d | fore_raw %d | fore_tl %d | fore_gtl %d | pilmean %d |'
                 ' refit_raw %d | refit_tl %d | cap %d | cap_refit %d | capwin %d | gapwin %d' % (
                     mode, m, len(s), g(s.g_fore_raw.abs().median()), g(s.g_fore_tl.abs().median()),
                     g(s.g_fore_gtl.abs().median()), g(s.g_pilmean.abs().median()),
                     g(s.g_refit_raw.abs().median()), g(s.g_refit_tl.abs().median()),
                     g(s.cap.median()), g(s.cap_refit.median()),
                     pc(s.cap_refit > s.cap), pc(s.g_fore_gtl.abs() < s.g_refit_tl.abs())))
    emit('ATMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])


if __name__ == '__main__':
    import pandas as pd
    from multiprocessing import Pool
    if sys.argv[1] == 'report':
        report(pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else OUT))
        print('PROBE_AT_DONE', flush=True); sys.exit(0)
    files = sorted(glob.glob(os.path.join(sys.argv[1], '*.csv')))
    if len(sys.argv) > 2:
        files = files[:int(sys.argv[2])]
    print('%d assay files, %d workers' % (len(files), WORKERS), flush=True)
    JL = os.path.splitext(OUT)[0] + '_rows.jsonl'
    rows, done = [], set()
    if os.path.exists(JL):
        for ln in open(JL):
            try:
                d = json.loads(ln); rows.append(d); done.add(d['assay'])
            except Exception:
                pass
    todo = [f for f in files if os.path.basename(f) not in done]
    print('resuming: %d done, %d to go' % (len(done), len(todo)), flush=True)
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, r in enumerate(pool.imap_unordered(run_one, todo)):
            for d in r:
                fh.write(json.dumps(d) + '\n')
            fh.flush(); rows.extend(r)
            if i % 10 == 0:
                print('  %d/%d assays, %d rows' % (i, len(todo), len(rows)), flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
    print('=== PROBE AT ===', flush=True)
    report(df)
    print('PROBE_AT_DONE', flush=True)
