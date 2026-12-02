"""Probe AB -- posterior-mean surrogates, and a Tweedie baseline that is not a straw man.

Two objections worth testing. First, the theory says a score that is a posterior mean
should carry little gap, and the strongest supervised models in protein fitness are
Gaussian-process style posterior means, so the measured overpromise rate may describe
the ridge rather than the field. Second, the Tweedie correction as implemented fails so
badly that it reads as a broken baseline rather than a fair comparison.

Surrogates here, all on the cached ESM-2 residue representation of the mutated site:
  lin   ridge, which is the posterior mean of a Gaussian process with a linear kernel
  rff   a radial basis function kernel approximated by random Fourier features, which
        is a genuine nonlinear posterior mean and the closest thing to a GP regressor
        that scales to twenty thousand candidates

The Tweedie correction is refitted with the kernel bandwidth chosen by cross-validated
likelihood on the calibration slice rather than a fixed rule, which is the fair version
of the comparison.
"""
import os, sys, json, glob
import numpy as np
import pandas as pd
from multiprocessing import Pool
from scipy.stats import spearmanr, norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probeE import parse, ridge_fit, predict
from probeH import tail_index, iso_fit

OUT     = os.environ.get('PROBEAB_OUT', 'probeAB.csv')
WORKERS = int(os.environ.get('PROBEAB_WORKERS', '6'))
ROWCAP  = int(os.environ.get('PROBEAB_ROWCAP', '20000'))
CACHE   = os.environ.get('PROBEW_CACHE', 'esm_cache')
FRACS   = (0.1, 0.3, 0.6)
KS      = (10, 20, 50)
SEEDS   = 5
CALIB   = 0.30
NRFF    = 512
AAS     = 'ACDEFGHIKLMNPQRSTVWY'
AAI     = {a: i for i, a in enumerate(AAS)}


def rff_map(X, W, b):
    return np.sqrt(2.0 / W.shape[1]) * np.cos(X @ W + b)


def tweedie(pc, yc, pt):
    """Efron's empirical Bayes correction with a cross-validated bandwidth."""
    pc = np.asarray(pc, float); yc = np.asarray(yc, float); pt = np.asarray(pt, float)
    sd = float(pc.std()) or 1e-9
    resid = float(np.std(yc - pc)) or 1e-9
    best, bestll = None, -np.inf
    for mult in (0.2, 0.35, 0.5, 0.75, 1.0, 1.5):
        h = mult * sd * len(pc) ** (-0.2)
        if h <= 0:
            continue
        ll = 0.0
        for i in range(0, len(pc), 1):
            d = (pc[i] - np.delete(pc, i)) / h
            dens = np.exp(-0.5 * d * d).sum() / (max(len(pc) - 1, 1) * h * np.sqrt(2 * np.pi))
            ll += np.log(max(dens, 1e-300))
        if ll > bestll:
            bestll, best = ll, h
    h = best if best else sd * len(pc) ** (-0.2)
    # score of the marginal density, evaluated at the candidate scores
    D = (pt[:, None] - pc[None, :]) / h
    Kd = np.exp(-0.5 * D * D)
    dens = Kd.sum(1) / (len(pc) * h * np.sqrt(2 * np.pi))
    dder = (Kd * (-D / h)).sum(1) / (len(pc) * h * np.sqrt(2 * np.pi))
    score = dder / np.maximum(dens, 1e-300)
    return pt + (resid ** 2) * score


def run_assay(f):
    try:
        return _run_assay(f)
    except Exception as e:
        print('FAILED', os.path.basename(f), type(e).__name__, e, flush=True)
        return []


def _run_assay(f):
    name = os.path.basename(f)
    cf = os.path.join(CACHE, name.replace('.csv', '.npy'))
    if not os.path.exists(cf):
        return []
    reps = np.load(cf).astype(np.float32)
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
    if len(parsed) < 200:
        return []
    d = reps.shape[1]
    X = np.zeros((len(parsed), d + 40), dtype=np.float32)
    for i, (wt, pos, mut) in enumerate(parsed):
        p = pos - 1
        if p < 0 or p >= len(reps):
            return []
        X[i, :d] = reps[p]
        if mut in AAI: X[i, d + AAI[mut]] = 1.0
        if wt in AAI:  X[i, d + 20 + AAI[wt]] = 1.0
    y = pd.to_numeric(df[sc].values[keep], errors='coerce').astype(float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    if len(y) < 200 or y.std() < 1e-9:
        return []
    tau = tail_index(y)
    n, out = len(y), []

    # random Fourier features for an RBF kernel, bandwidth from the median distance
    rs = np.random.RandomState(0)
    sub = X[rs.choice(n, size=min(400, n), replace=False)]
    dd = np.sqrt(np.maximum(((sub[:200, None, :] - sub[None, :200, :]) ** 2).sum(-1), 0))
    med = float(np.median(dd[dd > 0])) if np.any(dd > 0) else 1.0
    gamma = 1.0 / max(med ** 2, 1e-9)
    W = rs.normal(scale=np.sqrt(2 * gamma), size=(X.shape[1], NRFF)).astype(np.float32)
    bb = rs.uniform(0, 2 * np.pi, size=NRFF).astype(np.float32)
    Z = rff_map(X, W, bb).astype(np.float32)

    for tf in FRACS:
        ntr = int(round(tf * n))
        if ntr < 100 or n - ntr < 100:
            continue
        for seed in range(SEEDS):
            try:
                rng = np.random.RandomState(1000 * seed + 7)
                idx = rng.permutation(n)
                tr, te = idx[:ntr], idx[ntr:]
                ncal = max(50, int(round(CALIB * ntr)))
                if ntr - ncal < 80:
                    continue
                fit_i, cal_i = tr[:-ncal], tr[-ncal:]
                if y[fit_i].std() < 1e-9 or y[cal_i].std() < 1e-9:
                    continue
                base = float(np.median(y[fit_i]))
                yte = y[te]
                for tag, F in (('lin', X), ('rff', Z)):
                    w, ym, mu, lam, A_inv, s2 = ridge_fit(F[fit_i], y[fit_i])
                    pc, _ = predict(F[cal_i], w, ym, mu, A_inv, s2)
                    pt, _ = predict(F[te], w, ym, mu, A_inv, s2)
                    if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                        continue
                    try:    g = iso_fit(pc, y[cal_i])
                    except Exception: g = lambda v: np.asarray(v, float)
                    iso_t = np.asarray(g(pt), float); iso_t[~np.isfinite(iso_t)] = 0.0
                    tw = pt
                    if tag == 'lin':
                        try:
                            tw = tweedie(pc, y[cal_i], pt)
                            tw = np.where(np.isfinite(tw), tw, pt)
                        except Exception:
                            tw = pt
                    rho = spearmanr(pt, yte).statistic
                    for K in KS:
                        if K > len(yte):
                            continue
                        top = np.argsort(-pt)[:K]
                        bestK = np.argsort(-yte)[:K]
                        ceiling = float(yte[bestK].mean() - base)
                        if abs(ceiling) < 1e-9:
                            continue
                        out.append(dict(
                            assay=name, model=tag, frac=tf, seed=seed, K=K, tau=tau,
                            ceiling=ceiling, realized=float(yte[top].mean() - base),
                            fc_raw=float(pt[top].mean() - base),
                            fc_iso=float(iso_t[top].mean() - base),
                            fc_tweed=float(np.asarray(tw)[top].mean() - base),
                            spearman=float(rho) if np.isfinite(rho) else None))
            except Exception as e:
                print('  fit-fail', name, tf, seed, type(e).__name__, e, flush=True)
                continue
    return out


def report(df):
    from scipy.stats import wilcoxon
    d = df[df.ceiling.abs() > 1e-9].copy()
    g = lambda v: int(round(1000 * float(np.median(v))))
    for model, m in d.groupby('model'):
        cell = m.groupby(['assay', 'frac', 'K'], as_index=False).median(numeric_only=True)
        a = cell.groupby('assay', as_index=False).median(numeric_only=True)
        sr = (a.fc_raw - a.realized) / a.ceiling
        si = (a.fc_iso - a.realized) / a.ceiling
        st = (a.fc_tweed - a.realized) / a.ceiling
        print('=== AB %s assays %d rho %d ===' % (model, len(a), g(a.spearman)), flush=True)
        print('ABmed_%s %d %d %d' % (model, g(sr), g(si), g(st)), flush=True)
        print('ABabs_%s %d %d %d' % (model, g(sr.abs()), g(si.abs()), g(st.abs())), flush=True)
        print('ABmeanabs_%s %d %d %d' % (model,
              int(round(1000 * sr.abs().mean())), int(round(1000 * si.abs().mean())),
              int(round(1000 * st.abs().mean()))), flush=True)
        print('ABover_%s %d' % (model, int(round(100 * float((sr > 0).mean())))), flush=True)
        try:    p = wilcoxon(si.abs(), sr.abs()).pvalue
        except Exception: p = float('nan')
        print('ABcmp_%s_iso_raw %d %d' % (model,
              round(100 * float((si.abs() < sr.abs()).mean())),
              round(np.log10(p)) if np.isfinite(p) and p > 0 else -999), flush=True)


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
    print('=== PROBE AB ===', flush=True)
    try:
        report(df)
    except Exception as e:
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AB_DONE', flush=True)
