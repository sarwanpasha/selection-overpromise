"""Probe AR -- where the affine-score assumption breaks, and what the tail index does there.

Theorem 3.3 assumes that fitness and the score are joined by a Gaussian copula and
that the score is affinely calibrated.  Under that assumption the fitness quantile
function and the rank accuracy determine everything: the gap, and also the slope of
fitness on the score within the top tenth of scores.  The second quantity can be
measured without selecting anything, so it tests the assumption.

For every dataset this probe measures the gap and the tail slope of a fitted score,
simulates both under the Gaussian copula with the dataset's own empirical quantile
function and rank accuracy, and reports
  dslope   measured minus copula-implied tail slope (the departure from the assumption)
  resid    measured minus copula-implied gap
Datasets: ProteinGym assays (ridge), the five datasets of Probe J and the five
Design-Bench tasks (ridge and a deep ensemble).
Usage: probeAR.py <assay_dir> <md_spec.json>
"""
import os, sys, json, glob, hashlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
WORKERS = int(os.environ.get('PROBEAR_WORKERS', '8'))
KS, CALIB, NSIM = (10, 20, 50), 0.30, 40000


def slope(x, y):
    vx = float(((x - x.mean()) ** 2).sum())
    return float(((x - x.mean()) * (y - y.mean())).sum() / vx) if vx > 1e-12 else np.nan


def tail_index(y):
    q = np.percentile(y, [50, 75, 99])
    return float((q[2] - q[0]) / (q[1] - q[0]) / 3.449049) if q[1] - q[0] > 1e-9 else np.nan


def copula(y, rho_s, ncand, rng):
    """Gap and tail slope implied by a Gaussian copula with the empirical quantiles of y."""
    r = float(np.clip(2 * np.sin(np.pi * rho_s / 6), -0.999, 0.999))
    z = rng.normal(size=NSIM)
    ys = np.sort(y)[np.clip((np.argsort(np.argsort(z)) * len(y)) // NSIM, 0, len(y) - 1)]
    u = r * z + np.sqrt(1 - r * r) * rng.normal(size=NSIM)
    b = slope(u, ys); sc = ys.mean() + b * (u - u.mean())
    t10 = sc >= np.quantile(sc, 0.9)
    base = np.median(ys); gaps = []
    for K in KS:
        q = K / float(ncand); nsel = max(5, int(round(q * NSIM)))
        top = np.argsort(-sc)[:nsel]; ceiling = np.sort(ys)[-nsel:].mean() - base
        gaps.append((sc[top].mean() - ys[top].mean()) / ceiling)
    return float(np.median(gaps)), slope(sc[t10], ys[t10])


def measure(X, y, fit, seeds, name, surr):
    from scipy.stats import spearmanr
    rows = []
    for seed in range(seeds):
        rng = np.random.RandomState(1000 * seed + 11)
        n = len(y); o = rng.permutation(n); tr, te = o[:n // 2], o[n // 2:]
        ncal = max(50, int(round(CALIB * len(tr)))); fit_i = tr[:-ncal]
        if len(fit_i) < 80 or len(te) < 100:
            continue
        pred = fit(X[fit_i], y[fit_i], seed)
        pt = np.asarray(pred(X[te]), float); yt = y[te]
        if not np.isfinite(pt).all() or yt.std() < 1e-9:
            continue
        base = float(np.median(y[fit_i])); gaps = []
        for K in KS:
            top = np.argsort(-pt)[:K]; ceiling = float(np.sort(yt)[-K:].mean() - base)
            if abs(ceiling) > 1e-9:
                gaps.append((pt[top].mean() - yt[top].mean()) / ceiling)
        if not gaps:
            continue
        rho = float(spearmanr(pt, yt).statistic)
        t10 = pt >= np.quantile(pt, 0.9)
        cg, cs = copula(y, rho, len(te), rng)
        rows.append(dict(name=name, surr=surr, seed=seed, tau=tail_index(y), rho=rho, gap=float(np.median(gaps)),
                         tslope=slope(pt[t10], yt[t10]) if t10.sum() >= 10 else np.nan, cgap=cg, cslope=cs))
    return rows


def pg_job(f):
    try:
        import probeAQ as aq
        from probeE import ridge_fit, predict
        L = aq.load_assay(f, singles_only=True)
        if L is None:
            return []
        X, y, _ = L
        if len(y) < 300 or y.std() < 1e-9:
            return []
        def fit(Xa, ya, seed):
            w, ym, mu, lam, A_inv, s2 = ridge_fit(Xa, ya)
            return lambda Z: predict(Z, w, ym, mu, A_inv, s2)[0]
        return measure(X, y, fit, 3, os.path.basename(f), 'ridge')
    except Exception as e:
        print('FAILED', os.path.basename(f), type(e).__name__, e, flush=True)
        return []


G = {}
def other_job(job):
    name, surr = job
    try:
        import probeAK as ak
        X, y = G[name]
        def fit(Xa, ya, seed):
            mu, sd = Xa.mean(0), Xa.std(0) + 1e-9
            f = ak.ridge_fit((Xa - mu) / sd, ya) if surr == 'ridge' else ak.ens_fit((Xa - mu) / sd, ya, seed)
            return lambda Z: f((Z - mu) / sd)
        return measure(X, y, fit, 5, name, surr)
    except Exception as e:
        print('FAILED', name, surr, type(e).__name__, e, flush=True)
        return []


def report(df):
    from scipy.stats import spearmanr
    L = []
    def emit(s):
        L.append(s); print(s, flush=True)
    g = lambda v: int(round(1000 * float(v)))
    def sp(a, b):
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 4:
            return (-9999, 0)
        r = spearmanr(a[ok], b[ok])
        if not (np.isfinite(r.statistic) and np.isfinite(r.pvalue)):
            return (-9999, 0)
        return g(r.statistic), int(np.floor(np.log10(max(r.pvalue, 1e-300))))
    a = df.groupby(['name', 'surr'], as_index=False).median(numeric_only=True)
    a['dslope'] = a.tslope - a.cslope; a['resid'] = a.gap - a.cgap
    p = a[a.name.str.endswith('.csv')]
    emit('ARpg n %d | gap %d cgap %d | tslope %d cslope %d | dslope %d %d %d' % (
        len(p), g(p.gap.median()), g(p.cgap.median()), g(p.tslope.median()), g(p.cslope.median()),
        g(p.dslope.median()), g(p.dslope.quantile(.25)), g(p.dslope.quantile(.75))))
    emit('ARpg corr gap~cgap %d %d | gap~tau %d %d | gap~tslope %d %d | resid~dslope %d %d | gap~dslope %d %d' % (
        sp(p.gap.values, p.cgap.values) + sp(p.gap.values, p.tau.values) + sp(p.gap.values, p.tslope.values)
        + sp(p.resid.values, p.dslope.values) + sp(p.gap.values, p.dslope.values)))
    A = np.c_[np.ones(len(p)), p.cgap.values, p.dslope.values]; ok = np.isfinite(A).all(1) & np.isfinite(p.gap.values)
    def r2(cols):
        Xm = A[ok][:, cols]; yv = p.gap.values[ok]
        beta = np.linalg.lstsq(Xm, yv, rcond=None)[0]; res = yv - Xm @ beta
        return g(1 - res.var() / yv.var()), beta
    r_c, _ = r2([0, 1]); r_cd, beta = r2([0, 1, 2])
    emit('ARpg r2 cgap %d | cgap+dslope %d | coef cgap %d dslope %d' % (r_c, r_cd, g(beta[1]), g(beta[2])))
    q = p.dslope.abs().quantile([1 / 3., 2 / 3.]).values
    for i, (lo, hi) in enumerate(((-1, q[0]), (q[0], q[1]), (q[1], 1e9))):
        s = p[(p.dslope.abs() > lo) & (p.dslope.abs() <= hi)]
        emit('ARpg tercile %d n %d absdslope %d | gap~tau %d %d | gap~cgap %d %d | absresid %d' % (
            (i + 1, len(s), g(s.dslope.abs().median())) + sp(s.gap.values, s.tau.values) + sp(s.gap.values, s.cgap.values)
            + (g(s.resid.abs().median()),)))
    o = a[~a.name.str.endswith('.csv')]
    for _, r in o.sort_values(['name', 'surr']).iterrows():
        emit('ARo %s %s tau %d rho %d | gap %d cgap %d | tslope %d cslope %d | dslope %d resid %d' % (
            r['name'], r.surr, g(r.tau), g(r.rho), g(r.gap), g(r.cgap), g(r.tslope), g(r.cslope), g(r.dslope), g(r.resid)))
    if len(o) >= 5:
        emit('ARo corr n %d gap~cgap %d %d | gap~tau %d %d | resid~dslope %d %d | gap~tslope %d %d' % (
            (len(o),) + sp(o.gap.values, o.cgap.values) + sp(o.gap.values, o.tau.values) + sp(o.resid.values, o.dslope.values)
            + sp(o.gap.values, o.tslope.values)))
    emit('ARMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])


if __name__ == '__main__':
    from multiprocessing import Pool
    if sys.argv[1] == 'report':
        report(pd.read_csv('probeAR.csv')); print('PROBE_AR_DONE', flush=True); sys.exit(0)
    files = sorted(glob.glob(os.path.join(sys.argv[1], '*.csv')))
    rows = []
    with Pool(WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(pg_job, files), 1):
            rows.extend(r)
            if i % 40 == 0:
                print('  probeAR %d/%d' % (i, len(files)), flush=True)
    if len(sys.argv) > 2:
        import probeAK as ak
        sp_ = os.path.abspath(sys.argv[2]); cwd = os.getcwd(); sys.path.insert(0, os.path.join(HERE, '..', 'multidomain')); sys.path.insert(0, os.path.dirname(sp_))
        import probeJ
        os.chdir(os.path.dirname(sp_))
        for s in json.load(open(sp_)):
            X, y = probeJ.load(s); G['md:' + s['name']] = (np.asarray(X, float), np.asarray(y, float))
        os.chdir(cwd)
        for t in ak.TASKS:
            try:
                X, y = ak.load(t); G['db:' + t] = (np.asarray(X, float), np.asarray(y, float))
            except Exception as e:
                print('skip', t, e, flush=True)
        jobs = [(n, s) for n in G for s in ('ridge', 'ens') if not (s == 'ens' and G[n][0].shape[1] > 3000)]
        with Pool(min(WORKERS, len(jobs))) as pool:
            for r in pool.map(other_job, jobs):
                rows.extend(r)
    df = pd.DataFrame(rows); df.to_csv('probeAR.csv', index=False)
    print('=== PROBE AR ===', flush=True)
    report(df)
    print('PROBE_AR_DONE', flush=True)
