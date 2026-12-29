"""Probe AI -- stronger conditional-mean surrogates and tail-aware recalibrators.

Two objections are tested on the random splits used throughout (half of the single
substitutions for training, the last 30% of a shuffled training half as calibration
slice, batches of 10, 20 and 50 from the other half).

1. Does a surrogate built to estimate a conditional mean still overpromise?
     ridge     the baseline
     rff       kernel (Gaussian process) posterior mean via 512 random Fourier features
     hgb       gradient boosting with early stopping on a validation split
     ens       deep ensemble: mean of 5 multilayer perceptrons with different seeds
     stack     cross-fitted stack: a non-negative linear blend of ridge, rff and hgb
               fitted on 3-fold out-of-fold predictions
   For each, the reported gap and the gap after isotonic recalibration.

2. Is isotonic the right recalibrator, or does a tail-aware alternative do better?
   All applied to the ridge score and fitted on the calibration slice only:
     lin       linear
     poly3     cubic polynomial
     qmap      quantile mapping of scores onto calibration fitness quantiles
     loclin    local linear regression, bandwidth by 5-fold cross-validation
     taillin   linear fit on the top 20% of calibration scores, isotonic below
     iso       isotonic regression
"""
import os, sys, json, glob, hashlib, warnings
import numpy as np
warnings.filterwarnings('ignore')

OUT     = os.environ.get('PROBEAI_OUT', 'probeAI.csv')
WORKERS = int(os.environ.get('PROBEAI_WORKERS', '8'))
ROWCAP  = int(os.environ.get('PROBEAI_ROWCAP', '8000'))
SEEDS, TRFRAC, CALIB, KS = 3, 0.5, 0.30, (10, 20, 50)
SURR    = ('ridge', 'rff', 'hgb', 'ens', 'stack')
RECAL   = ('lin', 'poly3', 'qmap', 'loclin', 'taillin', 'iso')


def rff_fit(Xf, yf, rng, D=512):
    sub = Xf[rng.choice(len(Xf), min(300, len(Xf)), replace=False)]
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    med = float(np.median(d2[d2 > 0])) if (d2 > 0).any() else 1.0
    W = rng.normal(size=(Xf.shape[1], D)) * np.sqrt(1.0 / med)
    b = rng.uniform(0, 2 * np.pi, D)
    Z = lambda X: np.sqrt(2.0 / D) * np.cos(X @ W + b)
    Zf = Z(Xf); ym = yf.mean()
    best = None
    n = len(yf); cut = int(0.8 * n)
    for lam in (1e-3, 1e-2, 1e-1, 1.0):
        A = Zf[:cut].T @ Zf[:cut] + lam * np.eye(D)
        w = np.linalg.solve(A, Zf[:cut].T @ (yf[:cut] - ym))
        e = float(((Zf[cut:] @ w + ym - yf[cut:]) ** 2).mean())
        if best is None or e < best[0]:
            best = (e, lam)
    A = Zf.T @ Zf + best[1] * np.eye(D)
    w = np.linalg.solve(A, Zf.T @ (yf - ym))
    return lambda X: Z(X) @ w + ym


def hgb_fit(Xf, yf, seed):
    from sklearn.ensemble import HistGradientBoostingRegressor
    m = HistGradientBoostingRegressor(learning_rate=0.06, max_iter=600, max_leaf_nodes=15, min_samples_leaf=3,
                                      early_stopping=True, validation_fraction=0.15,
                                      n_iter_no_change=20, random_state=seed)
    m.fit(Xf, yf)
    return m.predict


def ens_fit(Xf, yf, seed):
    from sklearn.neural_network import MLPRegressor
    mu, sd = yf.mean(), yf.std() + 1e-12
    ms = []
    for j in range(5):
        m = MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, early_stopping=True,
                         validation_fraction=0.15, n_iter_no_change=10, max_iter=150,
                         random_state=100 * seed + j)
        m.fit(Xf, (yf - mu) / sd); ms.append(m)
    return lambda X: mu + sd * np.mean([m.predict(X) for m in ms], axis=0)


def linfit(x, y):
    vx = float(((x - x.mean()) ** 2).sum())
    b = float(((x - x.mean()) * (y - y.mean())).sum() / vx) if vx > 1e-12 else 0.0
    a = float(y.mean() - b * x.mean())
    return lambda v: a + b * np.asarray(v, float)


def poly3(x, y):
    mu, sd = x.mean(), x.std() + 1e-12
    c = np.polyfit((x - mu) / sd, y, 3)
    lo, hi = x.min(), x.max()
    return lambda v: np.polyval(c, (np.clip(np.asarray(v, float), lo, hi) - mu) / sd)


def qmap(x, y):
    xs, ys = np.sort(x), np.sort(y)
    return lambda v: np.interp(np.asarray(v, float), xs, ys)


def loclin(x, y, rng):
    sd = x.std() + 1e-12
    def fit(h, xt, yt):
        def g(v):
            v = np.asarray(v, float); out = np.empty(len(v))
            for i, q in enumerate(v):
                w = np.exp(-0.5 * ((xt - q) / h) ** 2)
                sw = w.sum()
                if sw < 1e-9:
                    out[i] = yt[np.argmin(np.abs(xt - q))]; continue
                xm = (w * xt).sum() / sw; ymn = (w * yt).sum() / sw
                sxx = (w * (xt - xm) ** 2).sum()
                b = (w * (xt - xm) * (yt - ymn)).sum() / sxx if sxx > 1e-12 else 0.0
                out[i] = ymn + b * (q - xm)
            return out
        return g
    n = len(x); idx = rng.permutation(n); folds = [idx[i::5] for i in range(5)]
    base = 1.06 * sd * n ** (-0.2)
    best = None
    for mult in (0.5, 1.0, 2.0, 4.0):
        h = base * mult; e = 0.0
        for ho in folds:
            tr = np.setdiff1d(idx, ho)
            e += float(((fit(h, x[tr], y[tr])(x[ho]) - y[ho]) ** 2).sum())
        if best is None or e < best[0]:
            best = (e, h)
    return fit(best[1], x, y)


def taillin(x, y, iso_fit):
    g = iso_fit(x, y)
    thr = np.quantile(x, 0.8)
    m = x >= thr
    if m.sum() < 8:
        return g
    t = linfit(x[m], y[m])
    return lambda v: np.where(np.asarray(v, float) >= thr, t(v), g(v))


def run_assay(f):
    try:
        return _run_assay(f)
    except Exception as e:
        print('FAILED', os.path.basename(f), type(e).__name__, e, flush=True)
        return []


def _run_assay(f):
    import pandas as pd
    from scipy.stats import spearmanr
    from scipy.optimize import nnls
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
        if g is not None and len(g) == 1:
            groups.append(g); keep.append(i)
    if len(groups) < 300:
        return []
    y = pd.to_numeric(df[sc].values[keep], errors='coerce').astype(float)
    positions = sorted({s[1] for g in groups for s in g})
    X = featurize_multi(groups, positions)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    if len(y) > ROWCAP:
        sel = np.random.RandomState(0).choice(len(y), ROWCAP, replace=False)
        X, y = X[sel], y[sel]
    n = len(y)
    if n < 300 or y.std() < 1e-9:
        return []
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
            fns = {'ridge': ridge(Xf, yf)}
            fns['rff'] = rff_fit(Xf, yf, np.random.RandomState(7 + seed))
            fns['hgb'] = hgb_fit(Xf, yf, seed)
            fns['ens'] = ens_fit(Xf, yf, seed)
            # cross-fitted stack of ridge, rff, hgb
            kf = [np.arange(len(yf))[i::3] for i in range(3)]
            oof = np.zeros((len(yf), 3))
            for ho in kf:
                trn = np.setdiff1d(np.arange(len(yf)), ho)
                oof[ho, 0] = ridge(Xf[trn], yf[trn])(Xf[ho])
                oof[ho, 1] = rff_fit(Xf[trn], yf[trn], np.random.RandomState(17 + seed))(Xf[ho])
                oof[ho, 2] = hgb_fit(Xf[trn], yf[trn], seed)(Xf[ho])
            ym = yf.mean()
            wts, _ = nnls(oof - ym, yf - ym)
            if wts.sum() <= 0:
                wts = np.array([1.0, 0.0, 0.0])
            fns['stack'] = lambda Z, w=wts, ym=ym: ym + sum(
                w[j] * (fns[k](Z) - ym) for j, k in enumerate(('ridge', 'rff', 'hgb')))
            for k in SURR:
                pc = np.asarray(fns[k](Xc), float); pt = np.asarray(fns[k](Xt), float)
                if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                    raise ValueError('nonfinite ' + k)
                preds[k] = (pc, pt)
        except Exception as e:
            print('  fit-fail', name, seed, type(e).__name__, e, flush=True)
            continue
        pc, pt = preds['ridge']
        rec = {}
        try:
            rec['lin'] = linfit(pc, yc)(pt)
            rec['poly3'] = poly3(pc, yc)(pt)
            rec['qmap'] = qmap(pc, yc)(pt)
            rec['iso'] = iso_or(pc, yc, pt)
            rec['taillin'] = np.asarray(taillin(pc, yc, iso_fit)(pt), float)
        except Exception as e:
            print('  recal-fail', name, seed, type(e).__name__, e, flush=True)
            continue
        llg = None
        for K in KS:
            if K > len(yt):
                continue
            ceiling = float(np.sort(yt)[-K:].mean() - base)
            if abs(ceiling) < 1e-9:
                continue
            row = dict(assay=name, seed=seed, K=K, ceiling=ceiling, n=int(n))
            for k in SURR:
                pck, ptk = preds[k]
                top = np.argsort(-ptk)[:K]
                real = float(yt[top].mean() - base)
                rho = spearmanr(ptk, yt).statistic
                row['real_' + k] = real
                row['raw_' + k] = float(ptk[top].mean() - base)
                row['iso_' + k] = float(iso_or(pck, yc, ptk[top]).mean() - base)
                row['rho_' + k] = float(rho) if np.isfinite(rho) else None
            top = np.argsort(-pt)[:K]
            for k in ('lin', 'poly3', 'qmap', 'iso', 'taillin'):
                row['rc_' + k] = float(np.mean(rec[k][top]) - base)
            if llg is None:
                llg = loclin(pc, yc, np.random.RandomState(seed))
            row['rc_loclin'] = float(np.mean(llg(pt[top])) - base)
            out.append(row)
    return out


def report(df):
    from scipy.stats import wilcoxon
    d = df[df.ceiling.abs() > 1e-9]
    cell = d.groupby(['assay', 'K'], as_index=False).median(numeric_only=True)
    a = cell.groupby('assay', as_index=False).median(numeric_only=True)
    lines = []
    def emit(s):
        lines.append(s); print(s, flush=True)
    g = lambda v: int(round(1000 * float(np.nanmedian(v))))
    def pw(x, y):
        ok = x.notna() & y.notna()
        win = int(round(100 * float((x[ok] < y[ok]).mean())))
        try:    p = float(wilcoxon(x[ok], y[ok]).pvalue)
        except Exception: p = 1.0
        if not np.isfinite(p): p = 1.0
        return win, int(np.floor(np.log10(max(p, 1e-300))))
    emit('AIn %d' % len(a))
    for k in SURR:
        raw = (a['raw_' + k] - a['real_' + k]) / a.ceiling
        iso = (a['iso_' + k] - a['real_' + k]) / a.ceiling
        cap = a['real_' + k] / a.ceiling
        w, p = pw(iso.abs(), raw.abs())
        emit('AIsurr_%s rho %d captured %d sgn %d abs %d over %d | iso sgn %d abs %d over %d win %d %d' % (
            k, g(a['rho_' + k]), g(cap), g(raw), g(raw.abs()), int(round(100 * float((raw > 0).mean()))),
            g(iso), g(iso.abs()), int(round(100 * float((iso > 0).mean()))), w, p))
    real = a['real_ridge']
    isoe = ((a['rc_iso'] - real) / a.ceiling).abs()
    for k in RECAL:
        gap = (a['rc_' + k] - real) / a.ceiling
        w, p = pw(isoe, gap.abs())
        emit('AIrecal_%s sgn %d abs %d mean %d over %d | iso_wins %d %d' % (
            k, g(gap), g(gap.abs()), int(round(1000 * float(gap.abs().mean()))),
            int(round(100 * float((gap > 0).mean()))), w, p))
    print('AIMD5 ' + hashlib.md5('\n'.join(lines).encode()).hexdigest()[:8], flush=True)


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
    print('probeAI %d files, %d workers; resuming %d, todo %d' % (len(files), WORKERS, len(done), len(todo)), flush=True)
    nrows = 0
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(run_assay, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush(); nrows += len(rows)
            if i % 20 == 0 or i == len(todo):
                print('  probeAI %d/%d done, %d rows' % (i, len(todo), nrows), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AI ===', flush=True)
    try:
        report(df)
    except Exception as e:
        import traceback; traceback.print_exc()
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AI_DONE', flush=True)
