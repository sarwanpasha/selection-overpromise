"""Probe AS -- offline model-based optimization on TF-Bind-8 with oracle-scored designs.

TF-Bind-8 is the one Design-Bench task with an exact oracle: every 8-mer has a
measured binding score.  Following the benchmark, the offline data are the lower half
of the scores.  A surrogate is trained on them, an optimizer searches sequence space
against the surrogate, and the designs it returns, which need not be in the offline
data, are scored by the oracle.

Surrogates: ridge, warped Gaussian process, deep ensemble, conservative objective
model, RoMA.  Optimizer: evolutionary search from the 128 best offline sequences, 50
generations, 4 single-site mutants per parent, keeping the 128 best by surrogate score.
For the final 128 designs: predicted minus oracle gain over the offline median,
divided by the gain of the best K sequences in the whole space, for the surrogate
(raw), isotonic and tail-linear recalibration on a held-out slice of the offline data,
and the guarded pilot rule after the oracle has scored m random designs of the 128.
"""
import os, sys, json, hashlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probeAK as ak
import probeAQ as aq

SEEDS, KS, PILOTS, NTRAIN, CALIB = 10, (10, 20, 50, 128), (5, 10, 20, 40), 10000, 0.30
POP, GENS, KIDS = 128, 50, 4
WORKERS = int(os.environ.get('PROBEAS_WORKERS', '10'))
SURR = tuple(os.environ.get('PROBEAS_SURR', 'ridge,gpw,ens,coms,roma').split(','))
G = {}


def onehot(T):
    X = np.zeros((len(T), T.shape[1] * 4), dtype=np.float32)
    for j in range(T.shape[1]):
        X[np.arange(len(T)), j * 4 + T[:, j]] = 1.0
    return X


def key(T):
    return (T * (4 ** np.arange(T.shape[1]))).sum(1)


def run_job(seed):
    try:
        return _run(seed)
    except Exception as e:
        import traceback; traceback.print_exc()
        print('FAILED', seed, type(e).__name__, e, flush=True)
        return []


def _run(seed):
    T, y, table = G['T'], G['y'], G['table']
    rng = np.random.RandomState(1000 * seed + 23)
    low = np.argsort(y)[:len(y) // 2]
    tr = rng.choice(low, min(NTRAIN, len(low)), replace=False)
    ncal = int(round(CALIB * len(tr))); fit_i, cal_i = tr[:-ncal], tr[-ncal:]
    Xf0 = onehot(T[fit_i]); mu, sd = Xf0.mean(0), Xf0.std(0) + 1e-9
    S = lambda TT: (onehot(TT) - mu) / sd
    Xf, Xc, yf, yc = S(T[fit_i]), S(T[cal_i]), y[fit_i], y[cal_i]
    base = float(np.median(yf)); ysort = np.sort(y)
    ymin, ymax = float(y.min()), float(y.max()); out = []
    for k in SURR:
        try:
            fn = {'ridge': lambda: ak.ridge_fit(Xf, yf), 'gpw': lambda: ak.gpw_fit(Xf, yf, np.random.RandomState(seed)),
                  'ens': lambda: ak.ens_fit(Xf, yf, seed), 'coms': lambda: ak.coms_fit(Xf, yf, seed),
                  'roma': lambda: ak.roma_fit(Xf, yf, seed)}[k]()
            pc = np.asarray(fn(Xc), float)
            pop = T[fit_i][np.argsort(-yf)[:POP]].copy()
            srng = np.random.RandomState(77 * seed + 5)
            for gen in range(GENS):
                kids = np.repeat(pop, KIDS, axis=0)
                pos = srng.randint(0, T.shape[1], len(kids))
                kids[np.arange(len(kids)), pos] = (kids[np.arange(len(kids)), pos] + srng.randint(1, 4, len(kids))) % 4
                allc = np.concatenate([pop, kids])
                _, u = np.unique(key(allc), return_index=True); allc = allc[np.sort(u)]
                sc = np.asarray(fn(S(allc)), float)
                pop = allc[np.argsort(-sc)[:POP]]
            pd_ = np.asarray(fn(S(pop)), float)
            yd = np.array([table.get(int(q), np.nan) for q in key(pop)])
            ok = np.isfinite(yd) & np.isfinite(pd_); pd_, yd = pd_[ok], yd[ok]
            if len(yd) < 100:
                raise ValueError('oracle coverage %d' % len(yd))
        except Exception as e:
            print('  fail', seed, k, type(e).__name__, e, flush=True); continue
        rec = {'raw': pd_, 'iso': ak.iso_fit(pc, yc)(pd_), 'tl': np.asarray(aq.taillin(pc, yc, ak.iso_fit)(pd_), float)}
        common = dict(seed=seed, surr=k, nd=int(len(yd)), score_max=(yd.max() - ymin) / (ymax - ymin),
                      score_med=(np.median(yd) - ymin) / (ymax - ymin),
                      best_offline=(yf.max() - ymin) / (ymax - ymin),
                      novel=float(np.mean(yd > y[low].max())))
        for K in KS:
            top = np.argsort(-pd_)[:K]; ceiling = float(ysort[-K:].mean() - base)
            row = dict(common, K=K, m=0, cap=float(yd[top].mean() - base) / ceiling)
            for q in rec:
                row[q] = float(rec[q][top].mean() - yd[top].mean()) / ceiling
            out.append(row)
        perm = np.random.RandomState(7919 * seed + 3).permutation(len(yd))
        for m in PILOTS:
            pil, ev = perm[:m], perm[m:]
            fc = aq.forecasts2(ak.iso_fit, pc, yc, pd_[pil], yd[pil], pd_[ev], yd[ev], np.random.RandomState(31 * seed + m))
            pe, ye = pd_[ev], yd[ev]
            for K in (10, 20, 50):
                top = np.argsort(-pe)[:K]; ceiling = float(ysort[-K:].mean() - base)
                row = dict(common, K=K, m=m)
                for q in ('raw', 'iso', 'tl', 'giso', 'gtl', 'pil_lin', 'pil_iso'):
                    row[q] = float(fc[q][top].mean() - ye[top].mean()) / ceiling
                out.append(row)
    return out


def report(df):
    L = []
    def emit(s):
        L.append(s); print(s, flush=True)
    g = lambda v: int(round(1000 * float(v)))
    pc = lambda b: int(round(100 * float(np.mean(b))))
    def q3(s, c):
        return g(s[c].median()), g(s[c].quantile(.25)), g(s[c].quantile(.75))
    for k in SURR:
        d = df[df.surr == k]
        if not len(d):
            continue
        a = d[d.m == 0].groupby('seed').median(numeric_only=True)
        emit('AS %s smax %d smed %d off %d novel %d cap %d | raw %d %d %d | iso %d %d %d | tl %d %d %d | over %d | isowin %d tlwin %d' % (
            (k, g(a.score_max.median()), g(a.score_med.median()), g(a.best_offline.median()), g(a.novel.median()), g(a.cap.median()))
            + q3(a, 'raw') + q3(a, 'iso') + q3(a, 'tl') + (pc(a.raw > 0), pc(a.iso.abs() < a.raw.abs()), pc(a.tl.abs() < a.raw.abs()))))
        for m in PILOTS:
            p = d[d.m == m].groupby('seed').median(numeric_only=True)
            emit('ASp %s %d | raw %d %d %d | giso %d %d %d | gtl %d %d %d | plin %d piso %d | gisowin %d gtlwin %d' % (
                (k, m) + q3(p, 'raw') + q3(p, 'giso') + q3(p, 'gtl') + (g(p.pil_lin.median()), g(p.pil_iso.median()),
                pc(p.giso.abs() < p.raw.abs()), pc(p.gtl.abs() < p.raw.abs()))))
    emit('ASMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])


if __name__ == '__main__':
    from multiprocessing import Pool
    if len(sys.argv) > 1 and sys.argv[1] == 'report':
        report(pd.read_csv('probeAS.csv')); print('PROBE_AS_DONE', flush=True); sys.exit(0)
    ak.NCAP = 10 ** 9
    X, y = ak.load('tfbind8')
    T = X.reshape(len(X), -1, 4).argmax(-1).astype(int)
    kk = key(T); t = pd.DataFrame(dict(k=kk, y=y)).groupby('k').y.mean()
    G.update(T=T, y=np.asarray(y, float), table={int(a): float(b) for a, b in t.items()})
    print('tfbind8 rows %d unique %d of %d' % (len(y), len(t), 4 ** T.shape[1]), flush=True)
    with Pool(WORKERS) as pool:
        rows = [r for res in pool.map(run_job, range(SEEDS)) for r in res]
    df = pd.DataFrame(rows); df.to_csv('probeAS.csv', index=False)
    print('=== PROBE AS ===', flush=True)
    report(df)
    print('PROBE_AS_DONE', flush=True)
