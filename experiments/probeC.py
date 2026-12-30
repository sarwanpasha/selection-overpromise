"""Probe C: how much of an in-silico design gain survives contact with the assay?

Design: for each deep mutational scan, fit a surrogate oracle on a small random
slice (what a real campaign would have), then "design" by selecting the top-k
sequences the surrogate likes best out of the held-out pool. Because a DMS
measures every single mutant, we can look up what those picks were REALLY worth.

  predicted_gain = surrogate's own estimate of the picks   (what a paper reports)
  realized_gain  = true measured fitness of the same picks (what you actually get)
  oracle_gain    = true fitness of the genuinely best picks (ceiling)

The gap between predicted and realized is surrogate exploitation, quantified.
usage: python probeC.py <dir_of_DMS_csvs> [n_assays]
"""
import os, sys, glob, numpy as np, pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from scipy.stats import spearmanr

AA = 'ACDEFGHIKLMNPQRSTVWY'; IDX = {a: i for i, a in enumerate(AA)}
DIR = sys.argv[1]
NMAX = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
OUTCSV = os.environ.get('PROBEC_OUT', os.path.join(os.path.dirname(os.path.abspath(DIR)), 'probeC.csv'))
WORKERS = int(os.environ.get('PROBEC_WORKERS', '8'))
ROWCAP = 20000
FRACS, K, SEEDS = (0.1, 0.3, 0.6), 20, 5


BL = {}          # BLOSUM62 via biopython-free minimal table (symmetric dict)
_b62 = """A R N D C Q E G H I L K M F P S T W Y V
A 4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
R -1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3
N -2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
D -2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
C 0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
E -1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
G 0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
H -2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
L -1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
K -1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
M -1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1
F -2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
S 1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2
T 0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
W -3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1
V 0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4"""
_rows = _b62.strip().split('\n'); _hdr = _rows[0].split()
for _r in _rows[1:]:
    _p = _r.split()
    for _c, _v in zip(_hdr, _p[1:]): BL[(_p[0], _c)] = float(_v)
KD = dict(zip(AA, [1.8,2.5,-3.5,-3.5,2.8,-0.4,-3.2,4.5,-3.9,3.8,1.9,-3.5,-1.6,-3.5,-4.5,-0.8,-0.7,4.2,-0.9,-1.3]))
VOL = dict(zip(AA, [88,108,111,138,189,60,153,166,168,166,162,114,112,143,173,89,116,140,227,193]))
CHG = dict(zip(AA, [0,0,-1,-1,0,0,0,0,1,0,0,0,0,0,1,0,0,0,0,0]))


def featurize(muts, L):
    """Additive, generalizing features: position one-hot, wt aa, mut aa, and
    substitution chemistry. Unlike one-hot(pos,aa) these are identifiable from
    a DMS where every single mutant is measured exactly once."""
    F = L + 40 + 5
    X = np.zeros((len(muts), F), np.float32)
    for r, m in enumerate(muts):
        subs = [t for t in str(m).split(':') if len(t) >= 3]
        if not subs: continue
        w = 1.0 / len(subs)
        for sub in subs:
            wt, aa = sub[0], sub[-1]
            try: pos = int(sub[1:-1]) - 1
            except ValueError: continue
            if not (0 <= pos < L): continue
            X[r, pos] += w
            if wt in IDX: X[r, L + IDX[wt]] += w
            if aa in IDX: X[r, L + 20 + IDX[aa]] += w
            if wt in IDX and aa in IDX:
                X[r, L + 40 + 0] += w * BL.get((wt, aa), 0.0)
                X[r, L + 40 + 1] += w * (KD[aa] - KD[wt])
                X[r, L + 40 + 2] += w * (VOL[aa] - VOL[wt]) / 100.0
                X[r, L + 40 + 3] += w * (CHG[aa] - CHG[wt])
                X[r, L + 40 + 4] += w * (1.0 if aa == 'P' or wt == 'P' else 0.0)
    return X


def run_assay(f):
    try:
        return _run_assay(f)
    except Exception as e:
        print('FAILED', os.path.basename(f), type(e).__name__, e, flush=True)
        return []


def _run_assay(f):
    out = []
    try:
        df = pd.read_csv(f)
    except Exception:
        return out
    cols = {c.lower(): c for c in df.columns}
    mc = cols.get('mutant'); sc = cols.get('dms_score') or cols.get('score')
    seqc = cols.get('mutated_sequence')
    if not mc or not sc: return out
    df = df[[mc, sc] + ([seqc] if seqc else [])].dropna()
    if len(df) < 300: return out
    if len(df) > ROWCAP: df = df.sample(ROWCAP, random_state=0)
    try:
        L = len(df[seqc].iloc[0]) if seqc else (
            max(int(t[1:-1]) for m in df[mc] for t in str(m).split(':') if len(t) > 2) + 1)
    except Exception:
        return out
    if L > 3000: return out
    X = featurize(df[mc].values, L); y = pd.to_numeric(df[sc], errors='coerce').values.astype(float)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    if len(y) < 300 or X.sum() == 0: return out
    name = os.path.basename(f)[:-4]
    for tf in FRACS:
        for seed in range(SEEDS):
            Xtr, Xte, ytr, yte = train_test_split(X, y, train_size=tf, random_state=seed)
            if len(ytr) < 50 or len(yte) < 5 * K: continue
            try:
                m = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit(Xtr, ytr)
                pred = m.predict(Xte)
            except Exception:
                continue
            if not np.isfinite(pred).all(): continue
            if np.std(pred) < 1e-6 or np.std(yte) < 1e-6: continue
            top = np.argsort(-pred)[:K]; best = np.argsort(-yte)[:K]
            base = float(np.median(ytr))
            out.append(dict(assay=name, frac=tf, seed=seed, n=len(y), L=L,
                            predicted=float(pred[top].mean()) - base,
                            realized=float(yte[top].mean()) - base,
                            ceiling=float(yte[best].mean()) - base,
                            spearman=float(spearmanr(pred, yte).correlation),
                            hit=float(np.isin(top, best).mean())))
    return out


if __name__ == '__main__':
    import warnings; warnings.filterwarnings('ignore')
    from multiprocessing import Pool
    files = sorted(glob.glob(os.path.join(DIR, '*.csv')))[:NMAX]
    print(f'{len(files)} assay files, {WORKERS} workers, rowcap {ROWCAP}', flush=True)
    import json
    JL = os.path.splitext(OUTCSV)[0] + '_rows.jsonl'
    rows, done = [], set()
    if os.path.exists(JL):
        for ln in open(JL):
            d = json.loads(ln); rows.append(d); done.add(d['assay'])
    todo = [f for f in files if os.path.basename(f)[:-4] not in done]
    print(f'resuming: {len(done)} assays already done, {len(todo)} to go', flush=True)
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, r in enumerate(pool.imap_unordered(run_assay, todo)):
            for d in r: fh.write(json.dumps(d) + '\n')
            fh.flush(); rows.extend(r)
            if i % 10 == 0: print(f'  {i}/{len(todo)} done, {len(rows)} rows', flush=True)
    R = pd.DataFrame(rows)
    if R.empty:
        print('no assays parsed'); sys.exit()
    A = R.groupby(['assay', 'frac']).mean(numeric_only=True).reset_index()
    A['shortfall'] = A.predicted - A.realized
    A['captured'] = A.realized / A.ceiling.replace(0, np.nan)
    print(f'\n=== {A.assay.nunique()} assays x {len(FRACS)} train fractions x {SEEDS} seeds, top-{K} selection')
    print(f'  surrogate-predicted gain   median {A.predicted.median():.3f}')
    print(f'  realized (true) gain       median {A.realized.median():.3f}')
    print(f'  ceiling (best possible)    median {A.ceiling.median():.3f}')
    print(f'  SHORTFALL predicted-realized  median {A.shortfall.median():.3f}'
          f'   ({(A.shortfall > 0).mean()*100:.0f}% of assays overpromise)')
    print(f'  fraction of ceiling captured  median {A.captured.median():.3f}')
    print(f'  held-out Spearman             median {A.spearman.median():.3f}')
    print(f'  overlap of picks with true best  median {A.hit.median():.3f}')
    A.to_csv(OUTCSV, index=False)
    print('\n--- the key test: does the shortfall survive a GOOD surrogate?')
    for lo, hi in ((0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 1.01)):
        s_ = A[(A.spearman >= lo) & (A.spearman < hi)]
        if len(s_) < 3: continue
        print(f'  held-out Spearman {lo:.1f}-{hi:.1f}  n={len(s_):4d}'
              f'  shortfall median {s_.shortfall.median():+.3f}'
              f'  overpromise {(s_.shortfall > 0).mean()*100:3.0f}%'
              f'  ceiling captured {s_.captured.median():.2f}')
    print('\nby training fraction:')
    for tf in FRACS:
        s_ = A[A.frac == tf]
        if len(s_) < 3: continue
        print(f'  frac {tf:.1f}  spearman {s_.spearman.median():.3f}'
              f'  shortfall {s_.shortfall.median():+.3f}  captured {s_.captured.median():.2f}')
    print('PROBE_C_DONE')
