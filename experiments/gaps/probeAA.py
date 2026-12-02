"""Probe AA -- splitting the gap into misspecification and estimation noise.

Two reviewers and the meta-decision ask for the same thing: the paper attributes the
gap to misspecification, while a separate literature attributes a selection gap to
estimation noise in a fitted score.  Both are present, and they can be separated.

\\Cref{thm:main} describes a population score and does not depend on how much training
data there is.  The noise term of \\cref{prop:finite} does, and it falls as the fit
improves.  So hold the candidate pool fixed, vary only the amount of training data, and
fit

    gap(n) = a + b / n ,

where a is what survives infinite data, the misspecification part, and b/n is the
estimation part at that sample size.  The candidate pool is fixed across the sweep so
the selection fraction never changes, which is what makes the two parts comparable.

The script also bootstraps the tail index, since it is built from a 99th percentile and
assays with a few hundred variants give it few points to work with.
"""
import os, sys, json, glob
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probeE import parse, featurize, ridge_fit, predict
from probeH import tail_index, iso_fit
from probeO import model_gap

OUT     = os.environ.get('PROBEAA_OUT', 'probeAA.csv')
WORKERS = int(os.environ.get('PROBEAA_WORKERS', '8'))
ROWCAP  = int(os.environ.get('PROBEAA_ROWCAP', '20000'))
POOL    = 0.40                      # fixed candidate pool, never used for fitting
SIZES   = (0.08, 0.15, 0.25, 0.35, 0.45, 0.60)   # share of the remaining 60%
KS      = (10, 20, 50)
SEEDS   = 5
CALIB   = 0.30
NBOOT   = 200


def tau_bootstrap(y, nboot=NBOOT, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    n = len(y)
    vals = np.empty(nboot)
    for b in range(nboot):
        vals[b] = tail_index(y[rng.integers(0, n, n)])
    vals = vals[np.isfinite(vals)]
    if len(vals) < 10:
        return float('nan'), float('nan'), float('nan')
    return (float(np.std(vals)), float(np.quantile(vals, 0.05)),
            float(np.quantile(vals, 0.95)))


def run_assay(f):
    try:
        return _run_assay(f)
    except Exception as e:
        print('FAILED', os.path.basename(f), type(e).__name__, e, flush=True)
        return []


def _run_assay(f):
    name = os.path.basename(f)
    df = pd.read_csv(f)
    sc = 'DMS_score' if 'DMS_score' in df.columns else df.columns[-1]
    mc = 'mutant' if 'mutant' in df.columns else df.columns[0]
    if len(df) > ROWCAP:
        df = df.sample(ROWCAP, random_state=0)
    parsed, keep = [], []
    for i, mm in enumerate(df[mc].astype(str).values):
        if '/' in mm or ':' in mm or ',' in mm:
            continue
        p = parse(mm)
        if p is not None:
            parsed.append(p); keep.append(i)
    if len(parsed) < 400:
        return []
    y = pd.to_numeric(df[sc].values[keep], errors='coerce').astype(float)
    positions = sorted({p[1] for p in parsed})
    X = featurize(parsed, positions)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    n = len(y)
    if n < 400 or y.std() < 1e-9:
        return []

    tau_full = tail_index(y)
    tsd, tlo, thi = tau_bootstrap(y)
    out = []
    for seed in range(SEEDS):
        rng = np.random.RandomState(1000 * seed + 7)
        idx = rng.permutation(n)
        npool = int(round(POOL * n))
        pool, rest = idx[:npool], idx[npool:]
        Xte, yte = X[pool], y[pool]
        if len(rest) < 150 or yte.std() < 1e-9:
            continue
        for frac in SIZES:
            try:
                ntr = int(round(frac * len(rest)))
                if ntr < 120:
                    continue
                tr = rest[:ntr]
                ncal = max(50, int(round(CALIB * ntr)))
                if ntr - ncal < 60:
                    continue
                fit_i, cal_i = tr[:-ncal], tr[-ncal:]
                if y[fit_i].std() < 1e-9 or y[cal_i].std() < 1e-9:
                    continue
                w, ym, mu, lam, A_inv, s2 = ridge_fit(X[fit_i], y[fit_i])
                pc, _ = predict(X[cal_i], w, ym, mu, A_inv, s2)
                pt, _ = predict(Xte, w, ym, mu, A_inv, s2)
                if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                    continue
                try:    g = iso_fit(pc, y[cal_i])
                except Exception: g = lambda v: np.asarray(v, float)
                iso_t = np.asarray(g(pt), float); iso_t[~np.isfinite(iso_t)] = 0.0
                base = float(np.median(y[fit_i]))
                rho = spearmanr(pt, yte).statistic
                rho_star = (float(np.clip(2.0 * np.sin(np.pi * rho / 6.0), -0.999, 0.999))
                            if np.isfinite(rho) else float('nan'))
                ys_tr = np.sort(y[tr])
                for K in KS:
                    if K > len(yte):
                        continue
                    q = K / float(len(yte))
                    top = np.argsort(-pt)[:K]
                    bestK = np.argsort(-yte)[:K]
                    ceiling = float(yte[bestK].mean() - base)
                    if abs(ceiling) < 1e-9:
                        continue
                    model_s = float('nan')
                    if np.isfinite(rho_star):
                        try:
                            fc_m, re_m, ce_m = model_gap(ys_tr, rho_star, q)
                            if abs(ce_m) > 1e-9:
                                model_s = (fc_m - re_m) / ce_m
                        except Exception:
                            pass
                    out.append(dict(
                        assay=name, seed=seed, frac=frac, K=K, q=q,
                        n_fit=int(len(fit_i)), n_pool=int(len(yte)),
                        tau=tau_full, tau_sd=tsd, tau_lo=tlo, tau_hi=thi,
                        ceiling=ceiling, realized=float(yte[top].mean() - base),
                        fc_raw=float(pt[top].mean() - base),
                        fc_iso=float(iso_t[top].mean() - base),
                        model_s=model_s if np.isfinite(model_s) else None,
                        spearman=float(rho) if np.isfinite(rho) else None))
            except Exception as e:
                print('  fit-fail', name, frac, seed, type(e).__name__, e, flush=True)
                continue
    return out


def report(df):
    d = df[df.ceiling.abs() > 1e-9].copy()
    d['s'] = (d.fc_raw - d.realized) / d.ceiling
    cell = d.groupby(['assay', 'frac', 'K'], as_index=False).median(numeric_only=True)
    g = lambda v: int(round(1000 * float(np.median(v))))
    print('AA assays %d cells %d' % (cell.assay.nunique(), len(cell)), flush=True)
    for fr in SIZES:
        sl = cell[cell.frac == fr]
        if len(sl):
            print('AAfrac_%s n %d gap %d rho %d' % (fr, int(sl.n_fit.median()),
                  g(sl.s), g(sl.spearman)), flush=True)
    # per assay: regress the gap on 1/n, the intercept is what survives infinite data
    rows = []
    for (a, K), sl in cell.groupby(['assay', 'K']):
        sl = sl[np.isfinite(sl.s) & (sl.n_fit > 0)]
        if len(sl) < 4:
            continue
        x = 1.0 / sl.n_fit.values
        A = np.vstack([x, np.ones(len(x))]).T
        coef, *_ = np.linalg.lstsq(A, sl.s.values, rcond=None)
        b, a0 = float(coef[0]), float(coef[1])
        nref = float(sl.n_fit.median())
        rows.append(dict(assay=a, K=K, intercept=a0, slope=b,
                         finite_at_ref=b / nref,
                         model_s=float(np.nanmedian(sl.model_s.values)),
                         tau=float(sl.tau.median())))
    r = pd.DataFrame(rows)
    if len(r):
        print('AAdecomp units %d' % len(r), flush=True)
        print('AAintercept %d' % g(r.intercept), flush=True)
        print('AAfinite_at_median_n %d' % g(r.finite_at_ref), flush=True)
        print('AAmodel %d' % g(r.model_s[np.isfinite(r.model_s)]), flush=True)
        tot = r.intercept + r.finite_at_ref
        share = (r.finite_at_ref / tot.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
        print('AAfinite_share_pct %d' % int(round(100 * float(np.nanmedian(share)))), flush=True)
        m = np.isfinite(r.intercept) & np.isfinite(r.model_s)
        if m.sum() > 20:
            rr = spearmanr(r.intercept[m], r.model_s[m])
            print('AAintercept_vs_model %d %d' % (round(1000 * rr.statistic),
                  round(np.log10(rr.pvalue)) if rr.pvalue > 0 else -999), flush=True)
        print('AAintercept_pos_pct %d' % int(round(100 * float((r.intercept > 0).mean()))), flush=True)
    a = cell.groupby('assay', as_index=False).median(numeric_only=True)
    print('AAtau_sd %d' % g(a.tau_sd), flush=True)
    print('AAtau_width %d' % g(a.tau_hi - a.tau_lo), flush=True)
    print('AAtau_relwidth_pct %d' % int(round(100 * float(np.median(
        (a.tau_hi - a.tau_lo) / a.tau.abs())))), flush=True)


if __name__ == '__main__':
    dpath = sys.argv[1]
    files = sorted(glob.glob(os.path.join(dpath, '*.csv')))
    JL = os.path.splitext(OUT)[0] + '_rows.jsonl'
    done = set()
    if os.path.exists(JL):
        for line in open(JL):
            try: done.add(json.loads(line)['assay'])
            except Exception: pass
    todo = [f for f in files if os.path.basename(f) not in done]
    print('%d files, %d workers; resuming %d, todo %d' % (len(files), WORKERS, len(done), len(todo)), flush=True)
    nrows = 0
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(run_assay, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush(); nrows += len(rows)
            if i % 20 == 0 or i == len(todo):
                print('  %d/%d done, %d rows' % (i, len(todo), nrows), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AA ===', flush=True)
    try:
        report(df)
    except Exception as e:
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AA_DONE', flush=True)
