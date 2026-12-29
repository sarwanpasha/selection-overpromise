"""Probe AJ -- surrogate families side by side with a tail diagnostic, conformal
recentering as a baseline, and assays of multiple substitutions on their own.

Random splits as in Probe AI (half for training, last 30% of the shuffled training half
as calibration slice, batches of 10, 20, 50 from the other half), 3 seeds.

Surrogates on the same features: ridge, deep ensemble, gradient boosting, random
forest, k nearest neighbours.  For each: rank accuracy, gap, gap after isotonic, and
three numbers that say what the score does in the tail:
  slope      least-squares slope of fitness on score over all candidates
  tailslope  the same slope within the top tenth of scores
  spread     (mean score of the batch - mean score) / (mean fitness of the batch -
             mean fitness), the promised lift over the delivered lift
A slope of one with a spread of one is a conditional mean; a tail slope below the
overall slope is a score that keeps climbing where fitness has flattened.

Recalibrators on the ridge score, all from the calibration slice:
  ccenter   split-conformal recentering: add the median calibration residual
  ctail     the same using calibration points in the top fifth of scores
  cbin      recentering within score deciles (Mondrian)
  iso, taillin (isotonic joined to a linear fit on the top fifth)

mode 'single': single substitutions.  mode 'multi': assays with at least 300 variants
carrying two or more substitutions, split at random among those variants only.
"""
import os, sys, json, glob, hashlib, warnings
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probeAI import hgb_fit, ens_fit, taillin

OUT     = os.environ.get('PROBEAJ_OUT', 'probeAJ.csv')
WORKERS = int(os.environ.get('PROBEAJ_WORKERS', '8'))
ROWCAP  = int(os.environ.get('PROBEAJ_ROWCAP', '8000'))
SEEDS, TRFRAC, CALIB, KS = 3, 0.5, 0.30, (10, 20, 50)
SURR    = ('ridge', 'ens', 'hgb', 'rf', 'knn')
RECAL   = ('ccenter', 'ctail', 'cbin', 'iso', 'taillin')


def rf_fit(Xf, yf, seed):
    from sklearn.ensemble import RandomForestRegressor
    m = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, max_features=0.33,
                              n_jobs=1, random_state=seed).fit(Xf, yf)
    return m.predict


def knn_fit(Xf, yf, seed):
    from sklearn.neighbors import KNeighborsRegressor
    best = None
    n = len(yf); cut = int(0.8 * n)
    for k in (5, 10, 20, 40):
        m = KNeighborsRegressor(n_neighbors=k, weights='distance').fit(Xf[:cut], yf[:cut])
        e = float(((m.predict(Xf[cut:]) - yf[cut:]) ** 2).mean())
        if best is None or e < best[0]:
            best = (e, k)
    m = KNeighborsRegressor(n_neighbors=best[1], weights='distance').fit(Xf, yf)
    return m.predict


def slope(x, y):
    vx = float(((x - x.mean()) ** 2).sum())
    return float(((x - x.mean()) * (y - y.mean())).sum() / vx) if vx > 1e-12 else np.nan


def run_assay(f):
    try:
        return _run_assay(f)
    except Exception as e:
        print('FAILED', os.path.basename(f), type(e).__name__, e, flush=True)
        return []


def _run_assay(f):
    import pandas as pd
    from scipy.stats import spearmanr
    from probeE import ridge_fit, predict
    from probeH import iso_fit
    from probeR import parse_multi, featurize_multi
    name = os.path.basename(f)
    df = pd.read_csv(f)
    sc = 'DMS_score' if 'DMS_score' in df.columns else df.columns[-1]
    mc = 'mutant' if 'mutant' in df.columns else df.columns[0]
    groups, keep = [], []
    for i, mm in enumerate(df[mc].astype(str).values):
        g = parse_multi(mm)
        if g is not None:
            groups.append(g); keep.append(i)
    if len(groups) < 300:
        return []
    yall = pd.to_numeric(df[sc].values[keep], errors='coerce').astype(float)
    nsub = np.array([len(g) for g in groups])
    positions = sorted({s[1] for g in groups for s in g})
    Xall = featurize_multi(groups, positions)
    okm = np.isfinite(yall) & np.isfinite(Xall).all(1)
    out = []
    def ridge(Xa, ya):
        w, ym, mu, lam, A_inv, s2 = ridge_fit(Xa, ya)
        return lambda Z: predict(Z, w, ym, mu, A_inv, s2)[0]
    def iso_or(x, yv, q):
        try:
            v = np.asarray(iso_fit(x, yv)(q), float)
            return np.where(np.isfinite(v), v, q)
        except Exception:
            return np.asarray(q, float)
    for mode, mask in (('single', okm & (nsub == 1)), ('multi', okm & (nsub > 1))):
        X, y = Xall[mask], yall[mask]
        if len(y) > ROWCAP:
            sel = np.random.RandomState(0).choice(len(y), ROWCAP, replace=False)
            X, y = X[sel], y[sel]
        n = len(y)
        if n < 300 or y.std() < 1e-9:
            continue
        fams = SURR if mode == 'single' else ('ridge',)
        for seed in range(SEEDS):
            rng = np.random.RandomState(1000 * seed + 11)
            o = rng.permutation(n)
            cut = int(round(TRFRAC * n))
            tr, te = o[:cut], o[cut:]
            ncal = max(50, int(round(CALIB * len(tr))))
            if len(tr) - ncal < 80 or len(te) < 100:
                continue
            fit_i, cal_i = tr[:-ncal], tr[-ncal:]
            Xf, yf, Xc, yc, Xt, yt = X[fit_i], y[fit_i], X[cal_i], y[cal_i], X[te], y[te]
            if yf.std() < 1e-9 or yc.std() < 1e-9:
                continue
            base = float(np.median(yf))
            preds = {}
            try:
                for k in fams:
                    fn = {'ridge': lambda: ridge(Xf, yf), 'ens': lambda: ens_fit(Xf, yf, seed),
                          'hgb': lambda: hgb_fit(Xf, yf, seed), 'rf': lambda: rf_fit(Xf, yf, seed),
                          'knn': lambda: knn_fit(Xf, yf, seed)}[k]()
                    pc = np.asarray(fn(Xc), float); pt = np.asarray(fn(Xt), float)
                    if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                        raise ValueError('nonfinite ' + k)
                    preds[k] = (pc, pt)
            except Exception as e:
                print('  fit-fail', name, mode, seed, type(e).__name__, e, flush=True)
                continue
            pc, pt = preds['ridge']
            res = pc - yc                                   # score minus fitness on the slice
            rec = {'ccenter': pt - np.median(res)}
            hi = pc >= np.quantile(pc, 0.8)
            rec['ctail'] = pt - (np.median(res[hi]) if hi.sum() >= 5 else np.median(res))
            edges = np.quantile(pc, np.linspace(0, 1, 11)[1:-1])
            bc, bt = np.searchsorted(edges, pc), np.searchsorted(edges, pt)
            shift = np.array([np.median(res[bc == j]) if (bc == j).sum() >= 3 else np.median(res) for j in range(10)])
            rec['cbin'] = pt - shift[bt]
            rec['iso'] = iso_or(pc, yc, pt)
            try:
                rec['taillin'] = np.asarray(taillin(pc, yc, iso_fit)(pt), float)
            except Exception:
                rec['taillin'] = rec['iso']
            for K in KS:
                if K > len(yt):
                    continue
                ceiling = float(np.sort(yt)[-K:].mean() - base)
                if abs(ceiling) < 1e-9:
                    continue
                row = dict(assay=name, mode=mode, seed=seed, K=K, ceiling=ceiling, n=int(n))
                for k in fams:
                    pck, ptk = preds[k]
                    top = np.argsort(-ptk)[:K]
                    rho = spearmanr(ptk, yt).statistic
                    row['real_' + k] = float(yt[top].mean() - base)
                    row['raw_' + k] = float(ptk[top].mean() - base)
                    row['iso_' + k] = float(iso_or(pck, yc, ptk[top]).mean() - base)
                    row['rho_' + k] = float(rho) if np.isfinite(rho) else None
                    row['slope_' + k] = slope(ptk, yt)
                    t10 = ptk >= np.quantile(ptk, 0.9)
                    row['tslope_' + k] = slope(ptk[t10], yt[t10]) if t10.sum() >= 10 else None
                    den = float(yt[top].mean() - yt.mean())
                    row['spread_' + k] = float((ptk[top].mean() - ptk.mean()) / den) if abs(den) > 1e-9 else None
                    row['sdratio_' + k] = float(ptk.std() / (yt.std() + 1e-12))
                top = np.argsort(-pt)[:K]
                for k in RECAL:
                    row['rc_' + k] = float(np.mean(rec[k][top]) - base)
                out.append(row)
    return out


def report(df):
    from scipy.stats import wilcoxon
    lines = []
    def emit(s):
        lines.append(s); print(s, flush=True)
    rng = np.random.RandomState(0)
    def med(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return float(np.median(v)) if len(v) else np.nan
    def ci(v, stat=med):
        v = np.asarray(v, float); v = v[np.isfinite(v)]; n = len(v)
        bs = [stat(v[rng.randint(0, n, n)]) for _ in range(1000)]
        return tuple(int(round(1000 * x)) for x in (stat(v), np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    def pw(x, y):
        ok = x.notna() & y.notna()
        win = int(round(100 * float((x[ok] < y[ok]).mean())))
        try:    p = float(wilcoxon(x[ok], y[ok]).pvalue)
        except Exception: p = 1.0
        if not np.isfinite(p): p = 1.0
        return win, int(np.floor(np.log10(max(p, 1e-300))))
    d = df[df.ceiling.abs() > 1e-9]
    for mode in ('single', 'multi'):
        m = d[d['mode'] == mode]
        if not len(m):
            continue
        cell = m.groupby(['assay', 'K'], as_index=False).median(numeric_only=True)
        a = cell.groupby('assay', as_index=False).median(numeric_only=True)
        emit('AJn_%s %d' % (mode, len(a)))
        for k in (SURR if mode == 'single' else ('ridge',)):
            raw = (a['raw_' + k] - a['real_' + k]) / a.ceiling
            iso = (a['iso_' + k] - a['real_' + k]) / a.ceiling
            w, p = pw(iso.abs(), raw.abs())
            emit('AJsurr_%s_%s rho %d %d %d | sgn %d %d %d | abs %d %d %d | over %d | isoabs %d %d %d | isosgn %d | win %d %d' % (
                (mode, k) + ci(a['rho_' + k]) + ci(raw) + ci(raw.abs())
                + (int(round(100 * float((raw > 0).mean()))),) + ci(iso.abs())
                + (int(round(1000 * med(iso))), w, p)))
            emit('AJdiag_%s_%s slope %d %d %d | tailslope %d %d %d | spread %d %d %d | sdratio %d %d %d' % (
                (mode, k) + ci(a['slope_' + k]) + ci(a['tslope_' + k]) + ci(a['spread_' + k]) + ci(a['sdratio_' + k])))
        real = a['real_ridge']
        isoe = ((a['rc_iso'] - real) / a.ceiling).abs()
        for k in RECAL:
            gap = (a['rc_' + k] - real) / a.ceiling
            w, p = pw(isoe, gap.abs())
            emit('AJrecal_%s_%s sgn %d %d %d | abs %d %d %d | over %d | iso_wins %d %d' % (
                (mode, k) + ci(gap) + ci(gap.abs()) + (int(round(100 * float((gap > 0).mean()))), w, p)))
    print('AJMD5 ' + hashlib.md5('\n'.join(lines).encode()).hexdigest()[:8], flush=True)


if __name__ == '__main__':
    import pandas as pd
    from multiprocessing import Pool
    dpath = sys.argv[1]
    files = sorted(glob.glob(os.path.join(dpath, '*.csv')))
    JL = os.path.splitext(OUT)[0] + '_rows.jsonl'
    done = set()
    if os.path.exists(JL):
        for line in open(JL):
            try: done.add(json.loads(line)['assay'])
            except Exception: pass
    todo = [f for f in files if os.path.basename(f) not in done]
    print('probeAJ %d files, %d workers; resuming %d, todo %d' % (len(files), WORKERS, len(done), len(todo)), flush=True)
    nrows = 0
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(run_assay, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush(); nrows += len(rows)
            if i % 20 == 0 or i == len(todo):
                print('  probeAJ %d/%d done, %d rows' % (i, len(todo), nrows), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AJ ===', flush=True)
    try:
        report(df)
    except Exception as e:
        import traceback; traceback.print_exc()
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AJ_DONE', flush=True)
