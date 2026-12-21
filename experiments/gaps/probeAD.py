"""Probe AD -- pilot-validated recalibration.

Probe AC showed that no single use of a pilot wins on every split: the calibration
shape with a pilot-fitted slope is best when the shift is a level or scale change, an
isotonic fit on the pilot alone is best when the shape itself changes, and plain
calibration isotonic is best when there is no shift.  The pilot can also arbitrate.

The rule here cross-validates each candidate forecast on the pilot (leave-one-out up to
20 points, 5-fold beyond) and uses the one with the smallest held-out squared error,
refitted on the whole pilot.  Nothing about the evaluated candidates enters the choice.
  sel    unweighted held-out error
  selt   held-out error weighted by the squared score percentile of each pilot point
         among the candidates, since the forecast concerns the top of the score range
Members: raw, iso (calibration), tr_aff, pil_lin, pil_iso, pool.
"""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probeAC import shrunk_affine, linfit, MODES, KS_LIST, SEEDS, CALIB, TRFRAC

PILOTS   = (10, 20, 40, 80)
MEMBERS  = ('raw', 'iso', 'tr_aff', 'pil_lin', 'pil_iso', 'pool')
METHODS  = MEMBERS + ('sel', 'selt', 'oracle')
OUT      = os.environ.get('PROBEAD_OUT', 'probeAD.csv')
WORKERS  = int(os.environ.get('PROBEAD_WORKERS', '8'))
ROWCAP   = int(os.environ.get('PROBEAD_ROWCAP', '20000'))


def member_predict(iso_fit, name, pc, yc, g_cal, sp, yp, sq):
    """Fit member `name` using the pilot (sp, yp) and predict at scores sq."""
    sq = np.asarray(sq, float)
    def iso_or(x, y, fb):
        try:
            g = iso_fit(x, y)
            v = np.asarray(g(sq), float)
            return np.where(np.isfinite(v), v, fb)
        except Exception:
            return fb
    if name == 'raw':
        return sq
    cal_q = np.asarray(g_cal(sq), float); cal_q = np.where(np.isfinite(cal_q), cal_q, sq)
    if name == 'iso':
        return cal_q
    if name == 'tr_aff':
        cal_p = np.asarray(g_cal(sp), float); cal_p = np.where(np.isfinite(cal_p), cal_p, sp)
        a, b, c = shrunk_affine(cal_p, yp)
        return c + b * (cal_q - c) + a
    if name == 'pil_lin':
        return linfit(sp, yp)(sq) if len(yp) >= 3 else np.full(len(sq), float(np.mean(yp)))
    if name == 'pil_iso':
        return iso_or(sp, yp, np.full(len(sq), float(np.mean(yp))))
    if name == 'pool':
        return iso_or(np.concatenate([pc, sp]), np.concatenate([yc, yp]), cal_q)
    raise KeyError(name)


def folds(m, rng):
    idx = rng.permutation(m)
    k = m if m <= 20 else 5
    return [idx[i::k] for i in range(k)]


def choose(iso_fit, pc, yc, g_cal, sp, yp, pct, rng):
    """Held-out error of every member on the pilot; returns the two selections."""
    m = len(yp)
    err = {k: np.zeros(m) for k in MEMBERS}
    for ho in folds(m, rng):
        tr = np.setdiff1d(np.arange(m), ho)
        for k in MEMBERS:
            p = member_predict(iso_fit, k, pc, yc, g_cal, sp[tr], yp[tr], sp[ho])
            err[k][ho] = (yp[ho] - p) ** 2
    w = pct ** 2
    plain = {k: float(err[k].mean()) for k in MEMBERS}
    tilt  = {k: float((w * err[k]).sum() / max(w.sum(), 1e-12)) for k in MEMBERS}
    return min(MEMBERS, key=lambda k: plain[k]), min(MEMBERS, key=lambda k: tilt[k])


def forecasts(iso_fit, pc, yc, sp, yp, se, ye, rng):
    try:
        g_cal = iso_fit(pc, yc); g_cal(np.asarray(pc[:2], float))
    except Exception:
        g_cal = lambda v: np.asarray(v, float)
    out = {k: member_predict(iso_fit, k, pc, yc, g_cal, sp, yp, se) for k in MEMBERS}
    allsc = np.concatenate([sp, se])
    pct = np.searchsorted(np.sort(allsc), sp, side='right') / float(len(allsc))
    a, b = choose(iso_fit, pc, yc, g_cal, sp, yp, pct, rng)
    out['sel'], out['selt'] = out[a], out[b]
    try:
        go = iso_fit(se, ye); v = np.asarray(go(se), float)
        out['oracle'] = np.where(np.isfinite(v), v, se)
    except Exception:
        out['oracle'] = np.asarray(ye, float)
    return out, a, b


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
                    fc, a, b = forecasts(iso_fit, pc, yc, pt[pil], yte[pil], pt[ev], yte[ev],
                                         np.random.RandomState(31 * seed + m))
                    pe, ye = pt[ev], yte[ev]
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
                                   pick=a, pickt=b)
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
            print('ADabs_%s_%d n %d : %s' % (mode, m, len(a), ' '.join(str(g(err[k])) for k in METHODS)), flush=True)
            for rule in ('sel', 'selt'):
                parts = []
                for other in MEMBERS:
                    x, y = err[rule], err[other]
                    okk = x.notna() & y.notna()
                    win = int(round(100 * float((x[okk] < y[okk]).mean())))
                    try:    p = wilcoxon(x[okk], y[okk]).pvalue
                    except Exception: p = 1.0
                    parts.append('%s %d %d' % (other, win, int(np.floor(np.log10(max(p, 1e-300))))))
                print('ADwin_%s_%s_%d : %s' % (rule, mode, m, ' | '.join(parts)), flush=True)
            for col in ('pick', 'pickt'):
                vc = sl[col].value_counts(normalize=True)
                print('ADpick_%s_%s_%d : %s' % (col, mode, m, ' '.join('%s %d' % (k, round(100 * vc.get(k, 0))) for k in MEMBERS)), flush=True)
    # pooled over the five splits: one number per (assay, split)
    for m in PILOTS:
        sl = d[d.m == m]
        cell = sl.groupby(['assay', 'mode', 'K'], as_index=False).median(numeric_only=True)
        a = cell.groupby(['assay', 'mode'], as_index=False).median(numeric_only=True)
        err = {k: ((a['fc_' + k] - a.realized) / a.ceiling).abs() for k in METHODS}
        print('ADpool_%d n %d : %s' % (m, len(a), ' '.join(str(g(err[k])) for k in METHODS)), flush=True)
        print('ADpoolmean_%d : %s' % (m, ' '.join(str(int(round(1000 * float(err[k].mean())))) for k in METHODS)), flush=True)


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
    print('probeAD %d files, %d workers; resuming %d, todo %d' % (len(files), WORKERS, len(done), len(todo)), flush=True)
    nrows = 0
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(run_assay, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush(); nrows += len(rows)
            if i % 20 == 0 or i == len(todo):
                print('  probeAD %d/%d done, %d rows' % (i, len(todo), nrows), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AD ===', flush=True)
    try:
        report(df)
    except Exception as e:
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AD_DONE', flush=True)
