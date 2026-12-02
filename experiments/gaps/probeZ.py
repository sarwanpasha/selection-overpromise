"""Probe Z -- the embedding regressor under distribution shift.

Probe W compared a ridge on ESM-2 residue representations against the descriptor ridge
on random splits only, and found the stronger model had the smaller gap.  That is the
in-distribution case.  Whether the advantage survives extrapolation is a separate
question, and the one a design campaign actually faces.

This runs the same regressor through the five splits of probe X, reusing the cached
representations so only the fits are repeated.  A variant carrying several
substitutions is represented by the sum of its per-substitution feature vectors, the
same convention probe R uses for the descriptor features.
"""
import os, sys, json, glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probeE import ridge_fit, predict
from probeH import tail_index, iso_fit
from probeR import parse_multi
from probeW import wt_sequence, load_model, embed_sequence, AAS, AAI

OUT     = os.environ.get('PROBEZ_OUT', 'probeZ.csv')
ROWCAP  = int(os.environ.get('PROBEZ_ROWCAP', '20000'))
CACHE   = os.environ.get('PROBEW_CACHE', 'esm_cache')
KS      = (10, 20, 50)
SEEDS   = 5
CALIB   = 0.30
TRFRAC  = 0.5
MODES   = ('rand', 'pos', 'aa', 'low', 'multi')
LAMBDAS = (0.0, 0.5, 1.0)


def features(groups, reps):
    """Sum of per-substitution features: residue state plus mutant and wild-type identity."""
    d = reps.shape[1]
    X = np.zeros((len(groups), d + 40), dtype=np.float32)
    for i, g in enumerate(groups):
        for wt, pos, mut in g:
            p = pos - 1
            if p < 0 or p >= len(reps):
                return None
            X[i, :d] += reps[p]
            if mut in AAI: X[i, d + AAI[mut]] += 1.0
            if wt in AAI:  X[i, d + 20 + AAI[wt]] += 1.0
    return X


def run_assay(path, ref, loader):
    name = os.path.basename(path)
    df = pd.read_csv(path)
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
    cf = os.path.join(CACHE, name.replace('.csv', '.npy'))
    if os.path.exists(cf):
        reps = np.load(cf).astype(np.float32)
    else:
        seq = wt_sequence(ref, name)
        if not seq:
            print('NOSEQ', name, flush=True); return []
        tok, mod, dev = loader()
        reps = embed_sequence(seq, tok, mod, dev)
        os.makedirs(CACHE, exist_ok=True)
        np.save(cf, reps.astype(np.float16))
        reps = reps.astype(np.float32)

    yall = pd.to_numeric(df[sc].values[keep], errors='coerce').astype(float)
    nsub = np.array([len(g) for g in groups])
    X = features(groups, reps)
    if X is None:
        print('POSOUT', name, flush=True); return []
    ok = np.isfinite(yall) & np.isfinite(X).all(1)
    X, yall, nsub = X[ok], yall[ok], nsub[ok]
    groups = [g for g, k in zip(groups, ok) if k]
    if len(yall) < 200 or yall.std() < 1e-9:
        return []
    pos_of = np.array([g[0][1] for g in groups])
    aa_of  = np.array([g[0][2] for g in groups])
    si = np.where(nsub == 1)[0]
    mi = np.where(nsub > 1)[0]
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
                    k = set(up[:max(1, int(round(TRFRAC * len(up))))].tolist())
                    z = np.array([p in k for p in pos_of[si]])
                    tr, te = si[z], si[~z]
                elif mode == 'aa':
                    ua = np.unique(aa_of[si]); rng.shuffle(ua)
                    k = set(ua[:max(1, int(round(TRFRAC * len(ua))))].tolist())
                    z = np.array([a in k for a in aa_of[si]])
                    tr, te = si[z], si[~z]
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
                if yall[fit_i].std() < 1e-9 or yall[cal_i].std() < 1e-9:
                    continue
                w, ym, mu, lam, A_inv, s2 = ridge_fit(X[fit_i], yall[fit_i])
                pc, _ = predict(X[cal_i], w, ym, mu, A_inv, s2)
                pt, _ = predict(X[te], w, ym, mu, A_inv, s2)
                if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                    continue
                try:    g = iso_fit(pc, yall[cal_i])
                except Exception: g = lambda v: np.asarray(v, float)
                iso_t = np.asarray(g(pt), float); iso_t[~np.isfinite(iso_t)] = 0.0
                base = float(np.median(yall[fit_i]))
                yte = yall[te]
                rho = spearmanr(pt, yte).statistic
                for K in KS:
                    if K > len(yte):
                        continue
                    top = np.argsort(-pt)[:K]
                    bestK = np.argsort(-yte)[:K]
                    ceiling = float(yte[bestK].mean() - base)
                    if abs(ceiling) < 1e-9:
                        continue
                    row = dict(assay=name, mode=mode, seed=seed, K=K, tau=tau,
                               ceiling=ceiling, realized=float(yte[top].mean() - base),
                               spearman=float(rho) if np.isfinite(rho) else None)
                    for lb in LAMBDAS:
                        mix = lb * iso_t + (1.0 - lb) * pt
                        row['fc_%03d' % int(lb * 100)] = float(mix[top].mean() - base)
                    out.append(row)
            except Exception as e:
                print('  fit-fail', name, mode, seed, type(e).__name__, e, flush=True)
                continue
    return out


def report(df):
    d = df[df.ceiling.abs() > 1e-9].copy()
    print('ORDER lambdas: ' + ' '.join(str(l) for l in LAMBDAS), flush=True)
    for mode, m in d.groupby('mode'):
        cell = m.groupby(['assay', 'K'], as_index=False).median(numeric_only=True)
        a = cell.groupby('assay', as_index=False).median(numeric_only=True)
        g = lambda v: int(round(1000 * float(np.median(v))))
        print('=== Z %s assays %d rho %d ===' % (mode, len(a), g(a.spearman)), flush=True)
        print('Zmed_%s %s' % (mode, ' '.join(
            str(g((a['fc_%03d' % int(l * 100)] - a.realized) / a.ceiling)) for l in LAMBDAS)), flush=True)
        print('Zabs_%s %s' % (mode, ' '.join(
            str(g(((a['fc_%03d' % int(l * 100)] - a.realized) / a.ceiling).abs())) for l in LAMBDAS)), flush=True)


if __name__ == '__main__':
    dpath, refpath = sys.argv[1], sys.argv[2]
    ref = pd.read_csv(refpath)
    files = sorted(glob.glob(os.path.join(dpath, '*.csv')))
    JL = os.path.splitext(OUT)[0] + '_rows.jsonl'
    done = set()
    if os.path.exists(JL):
        for line in open(JL):
            try: done.add(json.loads(line)['assay'])
            except Exception: pass
    todo = [f for f in files if os.path.basename(f) not in done]
    print('%d files; resuming %d, todo %d' % (len(files), len(done), len(todo)), flush=True)
    state = {}
    def loader():
        if 'm' not in state:
            state['m'] = load_model()
        return state['m']
    nrows = 0
    with open(JL, 'a') as fh:
        for i, path in enumerate(todo, 1):
            try:
                rows = run_assay(path, ref, loader)
            except Exception as e:
                print('FAILED', os.path.basename(path), type(e).__name__, e, flush=True)
                rows = []
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush(); nrows += len(rows)
            if i % 20 == 0 or i == len(todo):
                print('  %d/%d done, %d rows' % (i, len(todo), nrows), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE Z ===', flush=True)
    try:
        report(df)
    except Exception as e:
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_Z_DONE', flush=True)
