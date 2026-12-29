"""Probe AG -- a sequential campaign in which every forecast precedes its measurement.

All earlier comparisons forecast a batch from one train/test split.  Here each assay
is run as a campaign.  A random 15% of the variants is measured first.  In each of four
rounds the surrogate is refitted on everything measured so far, a pilot of 20 random
candidates is measured, the top 20 remaining candidates by score are chosen, every
forecast for that batch is fixed, and only then is the batch measured and added, with
the pilot, to the training data.  From the second round on the training data contain
earlier selected batches, so the calibration slice is no longer a random sample of the
candidates: the shift is the one a real campaign produces, not one we construct.

Forecasts: raw, iso (calibration slice of the measured data), tr_aff, pil_iso, pool,
guard (the guarded pilot rule of Probe AE), oracle.
"""
import os, sys, json, glob, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probeAE

OUT     = os.environ.get('PROBEAG_OUT', 'probeAG.csv')
WORKERS = int(os.environ.get('PROBEAG_WORKERS', '8'))
ROWCAP  = int(os.environ.get('PROBEAG_ROWCAP', '20000'))
ROUNDS, K, PILOT, SEEDS, INIT, CALIB = 4, 20, 20, 5, 0.15, 0.30
KEEP    = ('raw', 'iso', 'tr_aff', 'pil_iso', 'pool', 'selt1', 'oracle')
NAMES   = ('raw', 'iso', 'tr_aff', 'pil_iso', 'pool', 'guard', 'oracle')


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
    if len(df) > ROWCAP:
        df = df.sample(ROWCAP, random_state=0)
    groups, keep = [], []
    for i, mm in enumerate(df[mc].astype(str).values):
        g = parse_multi(mm)
        if g is not None and len(g) == 1:
            groups.append(g); keep.append(i)
    if len(groups) < 600:
        return []
    y = pd.to_numeric(df[sc].values[keep], errors='coerce').astype(float)
    positions = sorted({s[1] for g in groups for s in g})
    X = featurize_multi(groups, positions)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    n = len(y)
    if n < 600 or y.std() < 1e-9:
        return []
    out = []
    for seed in range(SEEDS):
        rng = np.random.RandomState(4000 + seed)
        perm = rng.permutation(n)
        n0 = max(150, int(round(INIT * n)))
        measured = list(perm[:n0]); cand = list(perm[n0:])
        for rnd in range(1, ROUNDS + 1):
            if len(cand) < PILOT + K + 60:
                break
            try:
                msr = np.array(measured); rng.shuffle(msr)
                ncal = max(50, int(round(CALIB * len(msr))))
                fit_i, cal_i = msr[:-ncal], msr[-ncal:]
                yf, yc = y[fit_i], y[cal_i]
                if yf.std() < 1e-9 or yc.std() < 1e-9:
                    break
                w, ym, mu, lam, A_inv, s2 = ridge_fit(X[fit_i], yf)
                pc, _ = predict(X[cal_i], w, ym, mu, A_inv, s2)
                c = np.array(cand)
                pt, _ = predict(X[c], w, ym, mu, A_inv, s2)
                if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                    break
                order = rng.permutation(len(c))
                pil, ev = order[:PILOT], order[PILOT:]
                fc, _, _ = probeAE.forecasts(iso_fit, pc, yc, pt[pil], y[c[pil]], pt[ev], y[c[ev]],
                                             np.random.RandomState(97 * seed + rnd))
                pe, ye = pt[ev], y[c[ev]]
                top = np.argsort(-pe)[:K]
                base = float(np.median(yf))
                ceiling = float(np.sort(ye)[-K:].mean() - base)
                rho = spearmanr(pe, ye).statistic
                if abs(ceiling) > 1e-9:
                    row = dict(assay=name, seed=seed, rnd=rnd, ceiling=ceiling,
                               realized=float(ye[top].mean() - base), ysd=float(y.std()),
                               spearman=float(rho) if np.isfinite(rho) else None,
                               ntrain=int(len(fit_i)))
                    for k, nm in zip(KEEP, NAMES):
                        v = float(np.mean(fc[k][top]) - base)
                        row['fc_' + nm] = v if np.isfinite(v) else None
                    out.append(row)
                chosen = set(c[ev][top].tolist()) | set(c[pil].tolist())
                measured = measured + sorted(chosen)
                cand = [i for i in cand if i not in chosen]
            except Exception as e:
                print('  round-fail', name, seed, rnd, type(e).__name__, e, flush=True)
                break
    return out


def report(df):
    from scipy.stats import wilcoxon
    d = df[df.ceiling.abs() > 1e-9].copy()
    lines = []
    def emit(s):
        lines.append(s); print(s, flush=True)
    def med(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        return int(round(1000 * float(np.median(v)))) if len(v) else -9999
    emit('ORDER ' + ' '.join(NAMES))
    for rnd in sorted(d.rnd.unique()) + [0]:
        sl = d if rnd == 0 else d[d.rnd == rnd]
        keys = ['assay', 'rnd'] if rnd == 0 else ['assay']
        a = sl.groupby(keys, as_index=False).median(numeric_only=True)
        gap = {k: (a['fc_' + k] - a.realized) / a.ceiling for k in NAMES}
        tag = 'all' if rnd == 0 else str(rnd)
        emit('AGabs_%s n %d : %s' % (tag, len(a), ' '.join(str(med(gap[k].abs())) for k in NAMES)))
        emit('AGsgn_%s : %s' % (tag, ' '.join(str(med(gap[k])) for k in NAMES)))
        emit('AGover_%s : %s' % (tag, ' '.join(str(int(round(100 * float((gap[k] > 0).mean())))) for k in NAMES)))
        emit('AGrho_%s %d' % (tag, med(a.spearman)))
        parts = []
        for o in ('raw', 'iso', 'tr_aff', 'pil_iso', 'pool'):
            x, yv = gap['guard'].abs(), gap[o].abs()
            okk = x.notna() & yv.notna()
            win = int(round(100 * float((x[okk] < yv[okk]).mean())))
            los = int(round(100 * float((x[okk] > yv[okk]).mean())))
            try:    p = float(wilcoxon(x[okk], yv[okk]).pvalue)
            except Exception: p = 1.0
            if not np.isfinite(p): p = 1.0
            parts.append('%s %d/%d %d' % (o, win, los, int(np.floor(np.log10(max(p, 1e-300))))))
        emit('AGwin_%s : %s' % (tag, ' | '.join(parts)))
        parts = []
        for o in ('raw',):
            x, yv = gap['iso'].abs(), gap[o].abs()
            okk = x.notna() & yv.notna()
            win = int(round(100 * float((x[okk] < yv[okk]).mean())))
            try:    p = float(wilcoxon(x[okk], yv[okk]).pvalue)
            except Exception: p = 1.0
            if not np.isfinite(p): p = 1.0
            parts.append('iso_vs_raw %d %d' % (win, int(np.floor(np.log10(max(p, 1e-300))))))
        emit('AGisowin_%s : %s' % (tag, ' '.join(parts)))
    print('AGMD5 ' + hashlib.md5('\n'.join(lines).encode()).hexdigest()[:8], flush=True)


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
    print('probeAG %d files, %d workers; resuming %d, todo %d' % (len(files), WORKERS, len(done), len(todo)), flush=True)
    nrows = 0
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(run_assay, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush(); nrows += len(rows)
            if i % 20 == 0 or i == len(todo):
                print('  probeAG %d/%d done, %d rows' % (i, len(todo), nrows), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AG ===', flush=True)
    try:
        report(df)
    except Exception as e:
        import traceback; traceback.print_exc()
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AG_DONE', flush=True)
