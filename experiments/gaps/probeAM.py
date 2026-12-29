"""Probe AM -- why the tail index does not order the datasets outside protein fitness.

The closed form describes a population score.  A fitted score adds an estimation term
that shrinks with training data (Proposition A.1), and the gap is also divided by the
achievable gain, which is small when the upper tail is short.  For each dataset of
Probe J this script holds out a fixed pool of candidates (40%), fits the surrogate on
10% to 100% of the remainder, and reports
  gap      (forecast - realized) / achievable gain, as in the paper
  gsd      the same numerator in units of the response standard deviation
  icpt     intercept of the gap regressed on 1 / (training size): the part of the gap
           that more data does not remove
  est      gap at the full training size minus the intercept: the estimation term
  slope / tailslope   least-squares slope of the response on the score over all
           candidates and within the top tenth of scores
for ridge regression (the Probe J surrogate) and a deep ensemble, before and after
isotonic recalibration.  Usage: probeAM.py specs.json
"""
import os, sys, json, hashlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'multidomain'))

FR, SEEDS, KS, CALIB, POOL = (0.1, 0.2, 0.4, 0.7, 1.0), 10, (10, 20, 50), 0.30, 0.40
WORKERS = int(os.environ.get('PROBEAM_WORKERS', '8'))
OUT = os.environ.get('PROBEAM_OUT', 'probeAM.csv')
SURR = ('ridge', 'ens')
GAUSS_Q = 3.449049


def tail_index(y):
    q = np.percentile(y, [50, 75, 99])
    return float((q[2] - q[0]) / max(q[1] - q[0], 1e-12) / GAUSS_Q)


def iso_fit(x, y):
    from sklearn.isotonic import IsotonicRegression
    ir = IsotonicRegression(out_of_bounds='clip').fit(np.asarray(x, float), np.asarray(y, float))
    return lambda v: ir.predict(np.asarray(v, float))


def ridge_fit(X, y):
    Xm, ym = X.mean(0), float(y.mean())
    Xc = X - Xm; d = Xc.shape[1]
    w = np.linalg.solve(Xc.T @ Xc + max(1e-6, 1e-2 * d) * np.eye(d), Xc.T @ (y - ym))
    return lambda Z: (Z - Xm) @ w + ym


def ens_fit(X, y, seed):
    from sklearn.neural_network import MLPRegressor
    mu, sd = y.mean(), y.std() + 1e-12
    ms = []
    for j in range(5):
        m = MLPRegressor(hidden_layer_sizes=(128, 128), alpha=1e-4, early_stopping=True,
                         validation_fraction=0.15, n_iter_no_change=10, max_iter=150,
                         random_state=100 * seed + j)
        m.fit(X, (y - mu) / sd); ms.append(m)
    return lambda Z: mu + sd * np.mean([m.predict(Z) for m in ms], axis=0)


def slope(x, y):
    vx = float(((x - x.mean()) ** 2).sum())
    return float(((x - x.mean()) * (y - y.mean())).sum() / vx) if vx > 1e-12 else np.nan


def run_job(job):
    try:
        return _run(*job)
    except Exception as e:
        print('  fail', job[0]['name'], job[1], type(e).__name__, e, flush=True)
        return []


def _run(spec, seed):
    from scipy.stats import spearmanr
    import probeJ
    X, y = probeJ.load(spec)
    n = len(y); tau = tail_index(y); ysd = float(y.std())
    rng = np.random.RandomState(1000 * seed + 11)
    idx = rng.permutation(n); npool = int(round(POOL * n))
    te, rest = idx[:npool], idx[npool:]
    yt = y[te]; out = []
    for f in FR:
        ntr = int(round(f * len(rest)))
        if ntr < 150:
            continue
        tr = rest[:ntr]; ncal = max(50, int(round(CALIB * ntr)))
        fit_i, cal_i = tr[:-ncal], tr[-ncal:]
        base = float(np.median(y[fit_i]))
        for k in SURR:
            if k == 'ens' and X.shape[1] > 3000:
                continue
            pr = ridge_fit(X[fit_i], y[fit_i]) if k == 'ridge' else ens_fit(X[fit_i], y[fit_i], seed)
            pc, pt = pr(X[cal_i]), pr(X[te])
            if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                continue
            it = iso_fit(pc, y[cal_i])(pt)
            rho = spearmanr(pt, yt).statistic
            t10 = pt >= np.quantile(pt, 0.9)
            for K in KS:
                top = np.argsort(-pt)[:K]
                ceiling = float(np.sort(yt)[-K:].mean() - base)
                if ceiling < 1e-9:
                    continue
                real = float(yt[top].mean() - base)
                out.append(dict(domain=spec['name'], seed=seed, f=f, nfit=int(len(fit_i)), surr=k, K=K,
                                n=int(n), d=int(X.shape[1]), tau=tau, ysd=ysd, rho=float(rho),
                                ceiling=ceiling, realized=real, raw=float(pt[top].mean() - base),
                                iso=float(it[top].mean() - base), slope=slope(pt, yt),
                                tslope=slope(pt[t10], yt[t10]) if t10.sum() >= 10 else None))
    return out


def report(df):
    L = []
    def emit(s):
        L.append(s); print(s, flush=True)
    g = lambda v: int(round(1000 * float(v)))
    d = df.copy()
    d['g_raw'] = (d.raw - d.realized) / d.ceiling
    d['g_iso'] = (d.iso - d.realized) / d.ceiling
    d['s_raw'] = (d.raw - d.realized) / d.ysd
    d['cap'] = d.realized / d.ceiling
    d['csd'] = d.ceiling / d.ysd
    for dom in sorted(d.domain.unique(), key=lambda x: d[d.domain == x].tau.iloc[0]):
        for k in SURR:
            m = d[(d.domain == dom) & (d.surr == k)]
            if not len(m):
                continue
            c = m.groupby(['f', 'K'], as_index=False).median(numeric_only=True)
            byf = c.groupby('f').median(numeric_only=True)
            icpts = []
            for K, x in c.groupby('K'):
                if len(x) >= 3:
                    A = np.c_[np.ones(len(x)), 1.0 / x.nfit.values]
                    icpts.append(np.linalg.lstsq(A, x.g_raw.values, rcond=None)[0][0])
            full = byf.iloc[-1]; small = byf.iloc[0]
            icpt = float(np.median(icpts)) if icpts else np.nan
            emit('AM %s %s n %d d %d tau %d | rho %d %d | gap %d %d | iso %d %d | gsd %d %d | csd %d | cap %d | icpt %d est %d | slope %d tailslope %d' % (
                dom, k, int(m.n.iloc[0]), int(m.d.iloc[0]), g(m.tau.iloc[0]),
                g(small.rho), g(full.rho), g(small.g_raw), g(full.g_raw), g(small.g_iso), g(full.g_iso),
                g(small.s_raw), g(full.s_raw), g(full.csd), g(full.cap),
                g(icpt) if np.isfinite(icpt) else -9999, g(full.g_raw - icpt) if np.isfinite(icpt) else -9999,
                g(full.slope), g(full.tslope) if np.isfinite(full.tslope) else -9999))
            fl = m[m.f == m.f.max()].groupby('seed').median(numeric_only=True)
            emit('AMfull %s %s raw %d %d %d | iso %d %d %d | isobetter %d' % (
                dom, k, g(fl.g_raw.median()), g(fl.g_raw.quantile(.25)), g(fl.g_raw.quantile(.75)),
                g(fl.g_iso.median()), g(fl.g_iso.quantile(.25)), g(fl.g_iso.quantile(.75)),
                round(100 * float((fl.g_iso.abs() < fl.g_raw.abs()).mean()))))
    emit('AMMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])
    open('probeAM_report.txt', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    from multiprocessing import Pool
    if len(sys.argv) > 2 and sys.argv[2] == 'report':
        report(pd.read_csv(OUT)); print('PROBE_AM_DONE', flush=True); sys.exit(0)
    specs = json.load(open(sys.argv[1]))
    jobs = [(sp, s) for sp in specs for s in range(SEEDS)]
    print('probeAM jobs %d workers %d' % (len(jobs), WORKERS), flush=True)
    rows = []
    with Pool(WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            rows.extend(r)
            if i % 5 == 0 or i == len(jobs):
                print('  probeAM %d/%d' % (i, len(jobs)), flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
    print('=== PROBE AM ===', flush=True)
    report(df)
    print('PROBE_AM_DONE', flush=True)
