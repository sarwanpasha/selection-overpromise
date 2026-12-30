"""Probe AO -- one pipeline for the two superconductor experiments.

The cross-domain table used the 81 engineered descriptors of the UCI superconductor
data with the Probe J protocol; the Design-Bench table used the 86 element-count
composition vectors of the Design-Bench release with the Probe AK protocol.  This
script runs both representations through the single Probe AK protocol (random half
for training, standardized inputs, cross-validated ridge and a deep ensemble, the
last 30% of training for calibration, batches of 10 to 128, 10 seeds) and reports
gap, captured gain, tail slope and the recalibrated gaps side by side.  It also runs
ridge on log(1 + count) compositions, which removes the linear extrapolation in raw
element counts.  Usage: probeAO.py md_spec.json  (run where designbench/ is visible)
"""
import os, sys, json, hashlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'multidomain'))
import probeAK as ak

SEEDS, KS, CALIB = 10, (10, 20, 50, 128), 0.30
WORKERS = int(os.environ.get('PROBEAO_WORKERS', '10'))
G = {}


def slope(x, y):
    vx = float(((x - x.mean()) ** 2).sum())
    return float(((x - x.mean()) * (y - y.mean())).sum() / vx) if vx > 1e-12 else np.nan


def run_job(job):
    rep, seed = job
    from scipy.stats import spearmanr
    X, y = G[rep]
    n = len(y); rng = np.random.RandomState(1000 * seed + 11)
    o = rng.permutation(n); tr, te = o[:n // 2], o[n // 2:]
    ncal = int(round(CALIB * len(tr))); fit_i, cal_i = tr[:-ncal], tr[-ncal:]
    mu, sd = X[fit_i].mean(0), X[fit_i].std(0) + 1e-9
    S = lambda A: (A - mu) / sd
    Xf, Xc, Xt = S(X[fit_i]), S(X[cal_i]), S(X[te]); yf, yc, yt = y[fit_i], y[cal_i], y[te]
    base = float(np.median(yf)); out = []
    for k in ('ridge', 'ens'):
        fn = ak.ridge_fit(Xf, yf) if k == 'ridge' else ak.ens_fit(Xf, yf, seed)
        pc, pt = np.asarray(fn(Xc), float), np.asarray(fn(Xt), float)
        it = ak.iso_fit(pc, yc)(pt); tl = np.asarray(ak.taillin(pc, yc)(pt), float)
        t10 = pt >= np.quantile(pt, 0.9)
        for K in KS:
            top = np.argsort(-pt)[:K]; ceiling = float(np.sort(yt)[-K:].mean() - base)
            real = float(yt[top].mean() - base)
            out.append(dict(rep=rep, seed=seed, surr=k, K=K, n=n, d=X.shape[1],
                            rho=float(spearmanr(pt, yt).statistic), cap=real / ceiling,
                            raw=(float(pt[top].mean() - base) - real) / ceiling,
                            iso=(float(it[top].mean() - base) - real) / ceiling,
                            tail=(float(tl[top].mean() - base) - real) / ceiling,
                            tslope=slope(pt[t10], yt[t10]),
                            zmax=float((pt.max() - yt.mean()) / yt.std())))
    return out


if __name__ == '__main__':
    from multiprocessing import Pool
    sp = os.path.abspath(sys.argv[1]); cwd = os.getcwd()
    sys.path.insert(0, os.path.dirname(sp))
    import probeJ
    spec = [s for s in json.load(open(sp)) if 'super' in s['name'].lower()][0]
    os.chdir(os.path.dirname(sp)); Xu, yu = probeJ.load(spec); os.chdir(cwd)
    Xd, yd = ak.load('superconductor')
    G['uci81'] = (np.asarray(Xu, float), np.asarray(yu, float))
    G['db86'] = (np.asarray(Xd, float), np.asarray(yd, float))
    G['db86log'] = (np.log1p(np.maximum(np.asarray(Xd, float), 0)), np.asarray(yd, float))
    L = []
    def emit(s):
        L.append(s); print(s, flush=True)
    g = lambda v: int(round(1000 * float(v)))
    for r, (X, y) in G.items():
        emit('AOdata %s n %d d %d ymean %d ysd %d ymax %d' % (r, len(y), X.shape[1], g(y.mean()), g(y.std()), g(y.max())))
    jobs = [(r, s) for r in G for s in range(SEEDS)]
    with Pool(WORKERS) as pool:
        rows = [x for res in pool.map(run_job, jobs) for x in res]
    df = pd.DataFrame(rows); df.to_csv('probeAO.csv', index=False)
    for r in G:
        for k in ('ridge', 'ens'):
            a = df[(df.rep == r) & (df.surr == k)].groupby('seed').median(numeric_only=True)
            q = lambda c: (g(a[c].median()), g(a[c].quantile(.25)), g(a[c].quantile(.75)))
            emit('AO %s %s rho %d cap %d | raw %d %d %d | iso %d %d %d | tail %d %d %d | tslope %d zmax %d' % (
                (r, k, g(a.rho.median()), g(a.cap.median())) + q('raw') + q('iso') + q('tail')
                + (g(a.tslope.median()), g(a.zmax.median()))))
    emit('AOMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])
    print('PROBE_AO_DONE', flush=True)
