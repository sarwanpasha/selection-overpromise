"""Probe AV -- optimizer-generated designs beyond TF-Bind-8.

Probe AS showed the gap on designs that an optimizer proposes rather than selects from
a held-out pool, on TF-Bind-8, the easiest possible case: 8-mers with an exhaustive
oracle.  This probe repeats it on harder tasks.

  tfbind10  10-mers, scored by lookup where the design appears in the measured table;
            the covered fraction of the final population is reported
  gfp       237-residue fluorescent protein variants, scored by a held-out oracle
  utr       50-base 5' UTRs, scored by a held-out oracle

The held-out oracle is a deep ensemble fitted on the whole dataset, including the upper
half that the surrogate never sees, with a different seed and a held-out 20% whose rank
correlation and R squared are reported alongside every gap, so the oracle's own error is
visible.  The offline data are the lower half of the measurements, per the benchmark.

Optimizer: evolutionary search from the best offline designs, mutating one site at a
time against the surrogate's score, as in Probe AS.

Usage: probeAV.py <task> [seeds]      probeAV.py report [csv]
"""
import os, sys, glob, json, hashlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probeAK as ak
import probeAQ as aq

TASKS = {'tfbind10': ('tf_bind_10-pho4', 'tf_bind_10', 4, 'lookup'),
         'gfp': ('gfp', 'gfp', 20, 'trained'),
         'utr': ('utr', 'utr', 4, 'trained')}
SEEDS = int(os.environ.get('PROBEAV_SEEDS', '5'))
KS, PILOTS = (10, 20, 50, 128), (5, 10, 20, 40)
POP, GENS, KIDS = 128, 50, 4
NTRAIN = int(os.environ.get('PROBEAV_NTRAIN', '10000'))
NORACLE = int(os.environ.get('PROBEAV_NORACLE', '30000'))
CALIB = 0.30
SURR = tuple(os.environ.get('PROBEAV_SURR', 'ridge,gpw,ens,coms,roma').split(','))
WORKERS = int(os.environ.get('PROBEAV_WORKERS', '5'))
G = {}


def download(task):
    folder, prefix, _, _ = TASKS[task]
    os.makedirs(ak.DATA, exist_ok=True)
    import urllib.request
    for i in range(60):
        got = True
        for part in ('x', 'y'):
            fn = '%s-%s-%d.npy' % (prefix, part, i)
            dst = os.path.join(ak.DATA, fn)
            if os.path.exists(dst) and os.path.getsize(dst) > 0:
                continue
            try:
                urllib.request.urlretrieve(ak.HF + folder + '/' + fn, dst + '.tmp')
                os.replace(dst + '.tmp', dst)
            except Exception:
                got = False
                if os.path.exists(dst + '.tmp'):
                    os.remove(dst + '.tmp')
                break
        if not got:
            break
    n = len(glob.glob(os.path.join(ak.DATA, prefix + '-x-*.npy')))
    print('download %s shards %d' % (task, n), flush=True)


def load_tokens(task):
    """Token matrix (n, L) of integers and the measurements, without one-hot."""
    _, prefix, _, _ = TASKS[task]
    xs, ys = [], []
    for i in range(60):
        fx = os.path.join(ak.DATA, '%s-x-%d.npy' % (prefix, i))
        fy = os.path.join(ak.DATA, '%s-y-%d.npy' % (prefix, i))
        if not (os.path.exists(fx) and os.path.exists(fy)):
            break
        xs.append(np.load(fx)); ys.append(np.load(fy))
    if not xs:
        raise SystemExit('no shards for %s; run download first' % task)
    X = np.concatenate(xs); y = np.concatenate(ys).reshape(-1).astype(float)
    X = X.reshape(len(X), -1).astype(np.int16)
    ok = np.isfinite(y)
    return X[ok], y[ok]


def onehot(T, A):
    X = np.zeros((len(T), T.shape[1] * A), dtype=np.float32)
    idx = np.arange(len(T))
    for j in range(T.shape[1]):
        X[idx, j * A + np.clip(T[:, j], 0, A - 1)] = 1.0
    return X


def keys(T):
    """Collision-free integer key for short alphabets, hash otherwise."""
    A = G['A']
    if T.shape[1] * np.log2(A) < 62:
        k = np.zeros(len(T), dtype=np.int64)
        for j in range(T.shape[1]):
            k = k * A + T[:, j].astype(np.int64)
        return k
    return np.array([hash(t.tobytes()) for t in np.ascontiguousarray(T.astype(np.int16))], dtype=np.int64)


def build_oracle(T, y, A, mode, seed=0):
    """Returns (score_fn, info).  Lookup where possible, else a held-out trained ensemble."""
    if mode == 'lookup':
        k = keys(T)
        t = pd.DataFrame(dict(k=k, y=y)).groupby('k').y.mean()
        table = {int(a): float(b) for a, b in t.items()}
        return (lambda TT: np.array([table.get(int(q), np.nan) for q in keys(TT)])), \
               dict(oracle='lookup', coverage=len(table), rho=1.0, r2=1.0)
    rng = np.random.RandomState(777 + seed)
    sel = rng.permutation(len(y))[:NORACLE]
    cut = int(0.8 * len(sel)); tr, ho = sel[:cut], sel[cut:]
    Xtr = onehot(T[tr], A); mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    fn = ak.ens_fit((Xtr - mu) / sd, y[tr], 4242 + seed)
    from scipy.stats import spearmanr
    ph = np.asarray(fn((onehot(T[ho], A) - mu) / sd), float)
    rho = float(spearmanr(ph, y[ho]).statistic)
    ss = float(((y[ho] - ph) ** 2).sum() / max(((y[ho] - y[ho].mean()) ** 2).sum(), 1e-12))
    return (lambda TT: np.asarray(fn((onehot(TT, A) - mu) / sd), float)), \
           dict(oracle='trained', coverage=len(sel), rho=rho, r2=1.0 - ss)


def run_job(seed):
    try:
        return _run(seed)
    except Exception as e:
        import traceback; traceback.print_exc()
        print('FAILED', seed, type(e).__name__, e, flush=True)
        return []


def _run(seed):
    T, y, A = G['T'], G['y'], G['A']
    oracle, info = G['oracle'], G['info']
    rng = np.random.RandomState(1000 * seed + 23)
    low = np.argsort(y)[:len(y) // 2]
    tr = rng.choice(low, min(NTRAIN, len(low)), replace=False)
    ncal = int(round(CALIB * len(tr))); fit_i, cal_i = tr[:-ncal], tr[-ncal:]
    X0 = onehot(T[fit_i], A); mu, sd = X0.mean(0), X0.std(0) + 1e-9
    S = lambda TT: (onehot(TT, A) - mu) / sd
    Xf, Xc, yf, yc = S(T[fit_i]), S(T[cal_i]), y[fit_i], y[cal_i]
    base = float(np.median(yf)); ysort = np.sort(y)
    ymin, ymax = float(y.min()), float(y.max()); out = []
    for k in SURR:
        try:
            fn = {'ridge': lambda: ak.ridge_fit(Xf, yf),
                  'gpw': lambda: ak.gpw_fit(Xf, yf, np.random.RandomState(seed)),
                  'ens': lambda: ak.ens_fit(Xf, yf, seed),
                  'coms': lambda: ak.coms_fit(Xf, yf, seed),
                  'roma': lambda: ak.roma_fit(Xf, yf, seed)}[k]()
            pc = np.asarray(fn(Xc), float)
            pop = T[fit_i][np.argsort(-yf)[:POP]].copy()
            srng = np.random.RandomState(77 * seed + 5)
            for gen in range(GENS):
                kids = np.repeat(pop, KIDS, axis=0)
                pos = srng.randint(0, T.shape[1], len(kids))
                kids[np.arange(len(kids)), pos] = (kids[np.arange(len(kids)), pos]
                                                  + srng.randint(1, A, len(kids))) % A
                allc = np.concatenate([pop, kids])
                _, u = np.unique(keys(allc), return_index=True); allc = allc[np.sort(u)]
                sc = np.asarray(fn(S(allc)), float)
                pop = allc[np.argsort(-sc)[:POP]]
            pd_ = np.asarray(fn(S(pop)), float)
            yd = np.asarray(oracle(pop), float)
            ok = np.isfinite(yd) & np.isfinite(pd_)
            cover = float(ok.mean()); pd_, yd = pd_[ok], yd[ok]
            if len(yd) < 50:
                raise ValueError('oracle coverage %d' % len(yd))
        except Exception as e:
            print('  fail', seed, k, type(e).__name__, e, flush=True); continue
        rec = {'raw': pd_, 'iso': ak.iso_fit(pc, yc)(pd_),
               'tl': np.asarray(aq.taillin(pc, yc, ak.iso_fit)(pd_), float)}
        common = dict(seed=seed, surr=k, nd=int(len(yd)), cover=cover,
                      orho=info['rho'], or2=info['r2'],
                      score_max=(yd.max() - ymin) / (ymax - ymin),
                      score_med=(float(np.median(yd)) - ymin) / (ymax - ymin),
                      best_offline=(yf.max() - ymin) / (ymax - ymin),
                      novel=float(np.mean(yd > y[low].max())))
        for K in KS:
            if K > len(yd):
                continue
            top = np.argsort(-pd_)[:K]; ceiling = float(ysort[-K:].mean() - base)
            if abs(ceiling) < 1e-9:
                continue
            row = dict(common, K=K, m=0, cap=float(yd[top].mean() - base) / ceiling)
            for q in rec:
                row[q] = float(rec[q][top].mean() - yd[top].mean()) / ceiling
            out.append(row)
        perm = np.random.RandomState(7919 * seed + 3).permutation(len(yd))
        for m in PILOTS:
            if len(yd) - m < 50:
                continue
            pil, ev = perm[:m], perm[m:]
            fc = aq.forecasts2(ak.iso_fit, pc, yc, pd_[pil], yd[pil], pd_[ev], yd[ev],
                               np.random.RandomState(31 * seed + m))
            pe, ye = pd_[ev], yd[ev]
            for K in (10, 20, 50):
                if K > len(ye):
                    continue
                top = np.argsort(-pe)[:K]; ceiling = float(ysort[-K:].mean() - base)
                if abs(ceiling) < 1e-9:
                    continue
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
    for task in sorted(df.task.unique()):
        t = df[df.task == task]
        emit('AVoracle %s rho %d r2 %d cover %d' % (task, g(t.orho.median()), g(t.or2.median()),
                                                    g(t.cover.median())))
        for k in SURR:
            d = t[t.surr == k]
            if not len(d):
                continue
            a = d[d.m == 0].groupby('seed').median(numeric_only=True)
            if len(a):
                emit('AV %s %s smax %d smed %d off %d novel %d cap %d | raw %d %d %d | iso %d %d %d |'
                     ' tl %d %d %d | over %d | isowin %d tlwin %d' % (
                         (task, k, g(a.score_max.median()), g(a.score_med.median()),
                          g(a.best_offline.median()), g(a.novel.median()), g(a.cap.median()))
                         + q3(a, 'raw') + q3(a, 'iso') + q3(a, 'tl')
                         + (pc(a.raw > 0), pc(a.iso.abs() < a.raw.abs()), pc(a.tl.abs() < a.raw.abs()))))
            for m in PILOTS:
                p = d[d.m == m].groupby('seed').median(numeric_only=True)
                if not len(p):
                    continue
                emit('AVp %s %s %d | raw %d | giso %d | gtl %d | plin %d piso %d | gisowin %d gtlwin %d' % (
                    task, k, m, g(p.raw.median()), g(p.giso.median()), g(p.gtl.median()),
                    g(p.pil_lin.median()), g(p.pil_iso.median()),
                    pc(p.giso.abs() < p.raw.abs()), pc(p.gtl.abs() < p.raw.abs())))
    emit('AVMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])


if __name__ == '__main__':
    from multiprocessing import Pool
    OUT = os.environ.get('PROBEAV_OUT', 'probeAV.csv')
    if sys.argv[1] == 'report':
        report(pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else OUT))
        print('PROBE_AV_DONE', flush=True); sys.exit(0)
    task = sys.argv[1]
    if task == 'download':
        for t in TASKS:
            download(t)
        sys.exit(0)
    T, y = load_tokens(task)
    A = TASKS[task][2]; mode = TASKS[task][3]
    G['A'] = A
    print('%s rows %d length %d alphabet %d' % (task, len(y), T.shape[1], A), flush=True)
    oracle, info = build_oracle(T, y, A, mode)
    print('oracle %s rho %.3f r2 %.3f' % (info['oracle'], info['rho'], info['r2']), flush=True)
    G.update(T=T, y=np.asarray(y, float), A=A, oracle=oracle, info=info)
    ns = int(sys.argv[2]) if len(sys.argv) > 2 else SEEDS
    with Pool(min(WORKERS, ns)) as pool:
        rows = [r for res in pool.map(run_job, range(ns)) for r in res]
    df = pd.DataFrame(rows); df['task'] = task
    fn = 'probeAV_%s.csv' % task
    df.to_csv(fn, index=False)
    print('=== PROBE AV %s ===' % task, flush=True)
    report(df)
    print('PROBE_AV_DONE', flush=True)
