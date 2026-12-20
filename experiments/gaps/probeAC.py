"""Probe AC -- pilot transfer recalibration under distribution shift.

Proposition 3.2 makes the conditional mean unbiased under the distribution the batch is
drawn from.  A calibration slice identifies that mean only when it is exchangeable with
the candidates, which is why isotonic recalibration helps on random splits and hurts on
two of the shifted ones.  A small random pilot of the candidates is exchangeable with
them by construction, but is too small to fit a conditional mean in the tail.

The rule tested here keeps the shape learned on the calibration slice and uses the
pilot only to move it: the residuals of the pilot against the calibration-fitted mean
give an offset (and optionally a slope), each shrunk by its own standard error with a
positive-part rule, so that with no evidence of shift the rule returns plain isotonic.

Forecasts recorded per pilot size m, all evaluated on the candidates outside the pilot:
  raw       the reported score
  iso       isotonic on the calibration slice
  lin       linear on the calibration slice
  raw_off   reported score plus the shrunk pilot offset
  pil_lin   linear regression fitted on the pilot alone
  pil_iso   isotonic fitted on the pilot alone
  pool      isotonic on calibration slice and pilot pooled
  tr_off    isotonic on the calibration slice plus the shrunk pilot offset   (the rule)
  tr_aff    the same with a shrunk slope
  oracle    isotonic fitted on the evaluated candidates themselves
"""
import os, sys, json, glob
import numpy as np

PILOTS   = (0, 10, 20, 40, 80)
METHODS  = ('raw', 'iso', 'lin', 'raw_off', 'pil_lin', 'pil_iso', 'pool', 'tr_off', 'tr_aff', 'oracle')
OUT      = os.environ.get('PROBEAC_OUT', 'probeAC.csv')
WORKERS  = int(os.environ.get('PROBEAC_WORKERS', '8'))
ROWCAP   = int(os.environ.get('PROBEAC_ROWCAP', '20000'))
KS_LIST  = (10, 20, 50)
SEEDS    = 5
CALIB    = 0.30
TRFRAC   = 0.5
MODES    = ('rand', 'pos', 'aa', 'low', 'multi')


def shrunk_mean(r):
    """Mean of r, shrunk toward zero by its standard error (positive-part rule)."""
    r = np.asarray(r, float)
    m = len(r)
    if m < 2:
        return 0.0
    a = float(r.mean())
    se2 = float(r.var(ddof=1)) / m
    if a == 0.0:
        return 0.0
    return a * max(0.0, 1.0 - se2 / (a * a))


def shrunk_affine(mc, y):
    """Slope and offset of y against the calibration-fitted mean mc, shrunk to (1, 0)."""
    mc = np.asarray(mc, float); y = np.asarray(y, float)
    m = len(y)
    c = float(mc.mean())
    x = mc - c
    sxx = float((x * x).sum())
    b = 1.0
    if m >= 5 and sxx > 1e-12:
        bh = float((x * (y - y.mean())).sum() / sxx)
        res = y - y.mean() - bh * x
        se2 = float((res * res).sum() / max(m - 2, 1)) / sxx
        d = bh - 1.0
        if d != 0.0:
            b = 1.0 + d * max(0.0, 1.0 - se2 / (d * d))
    a = shrunk_mean(y - c - b * x)
    return a, b, c


def linfit(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    vx = float(((x - x.mean()) ** 2).sum())
    b = float(((x - x.mean()) * (y - y.mean())).sum() / vx) if vx > 1e-12 else 0.0
    a = float(y.mean() - b * x.mean())
    return lambda v: a + b * np.asarray(v, float)


def forecasts(iso_fit, pc, yc, pt_pil, y_pil, pt_ev, y_ev):
    """Every forecast for the evaluated candidates, as arrays aligned with pt_ev."""
    def safe(fit_x, fit_y):
        try:
            g = iso_fit(fit_x, fit_y)
            g(np.asarray(fit_x[:2], float))
            return g
        except Exception:
            return None
    clean = lambda v, fb: np.where(np.isfinite(v), v, fb)
    out = {'raw': np.asarray(pt_ev, float)}
    g = safe(pc, yc)
    iso_ev = clean(np.asarray(g(pt_ev), float), pt_ev) if g else np.asarray(pt_ev, float)
    out['iso'] = iso_ev
    out['lin'] = linfit(pc, yc)(pt_ev)
    m = len(y_pil)
    if m >= 2:
        iso_p = clean(np.asarray(g(pt_pil), float), pt_pil) if g else np.asarray(pt_pil, float)
        out['raw_off'] = out['raw'] + shrunk_mean(y_pil - pt_pil)
        out['tr_off'] = iso_ev + shrunk_mean(y_pil - iso_p)
        a, b, c = shrunk_affine(iso_p, y_pil)
        out['tr_aff'] = c + b * (iso_ev - c) + a
        out['pil_lin'] = linfit(pt_pil, y_pil)(pt_ev) if m >= 3 else np.full(len(pt_ev), float(np.mean(y_pil)))
        gp = safe(pt_pil, y_pil)
        out['pil_iso'] = clean(np.asarray(gp(pt_ev), float), pt_ev) if gp else out['pil_lin']
        gq = safe(np.concatenate([pc, pt_pil]), np.concatenate([yc, y_pil]))
        out['pool'] = clean(np.asarray(gq(pt_ev), float), pt_ev) if gq else iso_ev
    else:
        for k in ('raw_off',):
            out[k] = out['raw']
        for k in ('tr_off', 'tr_aff', 'pool'):
            out[k] = iso_ev
        out['pil_lin'] = np.full(len(pt_ev), np.nan)
        out['pil_iso'] = np.full(len(pt_ev), np.nan)
    go = safe(pt_ev, y_ev)
    out['oracle'] = clean(np.asarray(go(pt_ev), float), pt_ev) if go else np.asarray(y_ev, float)
    return out


def run_assay(f):
    try:
        return _run_assay(f)
    except Exception as e:
        print('FAILED', os.path.basename(f), type(e).__name__, e, flush=True)
        return []


def _run_assay(f):
    import pandas as pd
    from scipy.stats import spearmanr
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from probeE import ridge_fit, predict
    from probeH import tail_index, iso_fit
    from probeR import parse_multi, featurize_multi
    name = os.path.basename(f)
    df = pd.read_csv(f)
    sc = 'DMS_score' if 'DMS_score' in df.columns else df.columns[-1]
    mc = 'mutant' if 'mutant' in df.columns else df.columns[0]
    if len(df) > ROWCAP:
        df = df.sample(ROWCAP, random_state=0)
    groups, keep = [], []
    for i, mm in enumerate(df[mc].astype(str).values):
        g = parse_multi(mm)
        if g is not None:
            groups.append(g); keep.append(i)
    if len(groups) < 200:
        return []
    yall = pd.to_numeric(df[sc].values[keep], errors='coerce').astype(float)
    nsub = np.array([len(g) for g in groups])
    positions = sorted({s[1] for g in groups for s in g})
    Xall = featurize_multi(groups, positions)
    ok = np.isfinite(yall) & np.isfinite(Xall).all(1)
    Xall, yall, nsub = Xall[ok], yall[ok], nsub[ok]
    groups = [g for g, k in zip(groups, ok) if k]
    if len(yall) < 200 or yall.std() < 1e-9:
        return []
    pos_of = np.array([g[0][1] for g in groups])
    aa_of  = np.array([g[0][2] for g in groups])
    si = np.where(nsub == 1)[0]
    mi = np.where(nsub > 1)[0]
    ysd = float(yall.std())
    tau = tail_index(yall)
    out = []
    for mode in MODES:
        if mode == 'multi':
            if len(si) < 200 or len(mi) < 100:
                continue
        elif len(si) < 300:
            continue
        for seed in range(SEEDS):
            try:
                rng = np.random.RandomState(1000 * seed + 11)
                if mode == 'multi':
                    tr, te = si.copy(), mi.copy(); rng.shuffle(tr)
                elif mode == 'rand':
                    o = si.copy(); rng.shuffle(o)
                    cut = int(round(TRFRAC * len(o)))
                    tr, te = o[:cut], o[cut:]
                elif mode == 'pos':
                    up = np.unique(pos_of[si]); rng.shuffle(up)
                    keepp = set(up[:max(1, int(round(TRFRAC * len(up))))].tolist())
                    inz = np.array([p in keepp for p in pos_of[si]])
                    tr, te = si[inz], si[~inz]
                elif mode == 'aa':
                    ua = np.unique(aa_of[si]); rng.shuffle(ua)
                    keepa = set(ua[:max(1, int(round(TRFRAC * len(ua))))].tolist())
                    inz = np.array([a in keepa for a in aa_of[si]])
                    tr, te = si[inz], si[~inz]
                else:
                    o = si[np.argsort(yall[si])]
                    cut = int(round(0.6 * len(o)))
                    tr, te = o[:cut].copy(), o[cut:].copy(); rng.shuffle(tr)
                if len(tr) < 150 or len(te) < 100:
                    continue
                ncal = max(50, int(round(CALIB * len(tr))))
                if len(tr) - ncal < 80:
                    continue
                fit_i, cal_i = tr[:-ncal], tr[-ncal:]
                yf, yc = yall[fit_i], yall[cal_i]
                if yf.std() < 1e-9 or yc.std() < 1e-9:
                    continue
                w, ym, mu, lam, A_inv, s2 = ridge_fit(Xall[fit_i], yf)
                pc, _ = predict(Xall[cal_i], w, ym, mu, A_inv, s2)
                pt, _ = predict(Xall[te], w, ym, mu, A_inv, s2)
                yte = yall[te]
                if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                    continue
                base = float(np.median(yf))
                prng = np.random.RandomState(7919 * seed + 3)
                perm = prng.permutation(len(te))
                for m in PILOTS:
                    if len(te) - m < 60:
                        continue
                    pil, ev = perm[:m], perm[m:]
                    fc = forecasts(iso_fit, pc, yc, pt[pil], yte[pil], pt[ev], yte[ev])
                    pe, ye = pt[ev], yte[ev]
                    rho = spearmanr(pe, ye).statistic
                    for K in KS_LIST:
                        if K > len(ye):
                            continue
                        top = np.argsort(-pe)[:K]
                        bestK = np.argsort(-ye)[:K]
                        ceiling = float(ye[bestK].mean() - base)
                        if abs(ceiling) < 1e-9:
                            continue
                        row = dict(assay=name, mode=mode, seed=seed, K=K, m=m, tau=tau, ysd=ysd,
                                   ceiling=ceiling, realized=float(ye[top].mean() - base),
                                   spearman=float(rho) if np.isfinite(rho) else None)
                        for k in METHODS:
                            v = float(np.mean(fc[k][top]) - base)
                            row['fc_' + k] = v if np.isfinite(v) else None
                        out.append(row)
            except Exception as e:
                print('  fit-fail', name, mode, seed, type(e).__name__, e, flush=True)
                continue
    return out


def report(df):
    from scipy.stats import wilcoxon
    d = df[df.ceiling.abs() > 1e-9].copy()
    g = lambda v: int(round(1000 * float(np.nanmedian(v))))
    print('ORDER ' + ' '.join(METHODS), flush=True)
    for mode in MODES:
        for m in PILOTS:
            sl = d[(d['mode'] == mode) & (d.m == m)]
            if not len(sl):
                continue
            cell = sl.groupby(['assay', 'K'], as_index=False).median(numeric_only=True)
            a = cell.groupby('assay', as_index=False).median(numeric_only=True)
            err = {k: ((a['fc_' + k] - a.realized) / a.ceiling).abs() for k in METHODS}
            print('ACabs_%s_%d n %d : %s' % (mode, m, len(a),
                  ' '.join(str(g(err[k])) if err[k].notna().any() else 'na' for k in METHODS)), flush=True)
            if m == 0:
                continue
            for rule in ('tr_off', 'tr_aff'):
                parts = []
                for other in ('raw', 'iso', 'lin', 'raw_off', 'pil_lin', 'pil_iso', 'pool'):
                    x, y = err[rule], err[other]
                    ok = x.notna() & y.notna()
                    win = int(round(100 * float((x[ok] < y[ok]).mean())))
                    try:    p = wilcoxon(x[ok], y[ok]).pvalue
                    except Exception: p = 1.0
                    e = int(np.floor(np.log10(max(p, 1e-300))))
                    parts.append('%s %d %d' % (other, win, e))
                print('ACwin_%s_%s_%d : %s' % (rule, mode, m, ' | '.join(parts)), flush=True)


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
    print('probeAC %d files, %d workers; resuming %d, todo %d' % (len(files), WORKERS, len(done), len(todo)), flush=True)
    nrows = 0
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(run_assay, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush(); nrows += len(rows)
            if i % 20 == 0 or i == len(todo):
                print('  probeAC %d/%d done, %d rows' % (i, len(todo), nrows), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AC ===', flush=True)
    try:
        report(df)
    except Exception as e:
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AC_DONE', flush=True)
