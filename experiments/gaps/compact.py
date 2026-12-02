"""Compact, integer-valued summaries of probeQ, probeR and probeS.

Values are medians over assays, scaled by 1000 and rounded, so that every figure is a
short integer. Win rates are percentages rounded to whole numbers. Reading long decimal
strings off a remote screen is error prone; this keeps every number to a few digits.
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

def assay_level(d, keys):
    cell = d.groupby(keys, as_index=False).median(numeric_only=True)
    return cell.groupby('assay', as_index=False).median(numeric_only=True)

def m1000(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return int(round(float(np.median(x)) * 1000)) if len(x) else -9999

def line(tag, vals):
    print(tag + ' ' + ' '.join(str(v) for v in vals), flush=True)

def q():
    if not os.path.exists('probeQ.csv'): return
    d = pd.read_csv('probeQ.csv'); d = d[d.ceiling > 1e-9]
    a = assay_level(d, ['assay', 'frac', 'K'])
    print('=== Q  assays %d ===' % len(a), flush=True)
    rules = ('raw', 'lin', 'iso', 'cviso', 'tailiso')
    s = {r: (a['fc_' + r] - a['realized']) / a['ceiling'] for r in rules}
    line('Qmed', [m1000(s[r]) for r in rules])
    line('Qabs', [m1000(s[r].abs()) for r in rules])
    for x, y in (('iso','raw'), ('lin','raw'), ('iso','lin'), ('cviso','iso'), ('tailiso','iso')):
        da, db = s[x].abs(), s[y].abs()
        try: p = wilcoxon(da, db).pvalue
        except Exception: p = float('nan')
        lp = int(round(np.log10(p))) if np.isfinite(p) and p > 0 else -999
        line('Qcmp_%s_%s' % (x, y), [int(round(100 * float((da < db).mean()))), lp])
    line('Qsigma_byfrac', [m1000(d[d.frac == f].sigma_n) for f in (0.1, 0.3, 0.6)])
    line('Qgap_byfrac', [m1000((d[d.frac == f].fc_raw - d[d.frac == f].realized) /
                               d[d.frac == f].ceiling) for f in (0.1, 0.3, 0.6)])
    line('Qbound_byfrac', [m1000(d[d.frac == f].fs_bound / d[d.frac == f].ceiling)
                           for f in (0.1, 0.3, 0.6)])
    cell = d.groupby(['assay', 'frac', 'K'], as_index=False).median(numeric_only=True)
    sr = (cell.fc_raw - cell.realized) / cell.ceiling
    from scipy.stats import spearmanr
    for col in ('tau', 'tau_train'):
        ok = np.isfinite(cell[col]) & np.isfinite(sr)
        r = spearmanr(cell[col][ok], sr[ok])
        line('Qtau_%s' % col, [int(round(1000 * r.statistic)),
                               int(round(np.log10(r.pvalue))) if r.pvalue > 0 else -999])
    line('Qlin_slope_pos_pct', [int(round(100 * float((cell.lin_slope > 0).mean())))])
    # mean of |s| over assays, to sit alongside the medians
    line('Qabsmean', [int(round(1000 * float(s[r].abs().mean()))) for r in rules])
    line('Qmedmean', [int(round(1000 * float(s[r].mean()))) for r in rules])
    # by training fraction, median and mean of the raw gap over cells
    for f in (0.1, 0.3, 0.6):
        c = cell[cell.frac == f]
        sr = (c.fc_raw - c.realized) / c.ceiling
        line('Qfrac_%s' % f, [int(round(1000 * float(sr.median()))),
                              int(round(1000 * float(sr.mean()))),
                              int(round(1000 * float(sr.abs().mean()))),
                              int(round(1000 * float(c.sigma_n.median())))])
    line('Qcells', [len(cell), int(cell.assay.nunique())])

def r():
    if not os.path.exists('probeR.csv'): return
    d = pd.read_csv('probeR.csv'); d = d[d.ceiling > 1e-9]
    rules = ('raw', 'lin', 'iso', 'cviso', 'tailiso')
    for mode, m in d.groupby('mode'):
        a = assay_level(m, ['assay', 'K'])
        s = {k: (a['fc_' + k] - a['realized']) / a['ceiling'] for k in rules}
        print('=== R %s assays %d rho %d ===' % (mode, len(a), m1000(a.spearman)), flush=True)
        line('Rmed_' + mode, [m1000(s[k]) for k in rules])
        line('Rabs_' + mode, [m1000(s[k].abs()) for k in rules])
        for x, y in (('iso','raw'), ('lin','raw'), ('iso','lin')):
            da, db = s[x].abs(), s[y].abs()
            try: p = wilcoxon(da, db).pvalue
            except Exception: p = float('nan')
            lp = int(round(np.log10(p))) if np.isfinite(p) and p > 0 else -999
            line('Rcmp_%s_%s_%s' % (mode, x, y),
                 [int(round(100 * float((da < db).mean()))), lp])

def s_():
    if not os.path.exists('probeS.csv'): return
    d = pd.read_csv('probeS.csv'); d = d[d.ceiling > 1e-9]
    for acq, m in d.groupby('acq'):
        a = assay_level(m, ['assay', 'frac', 'K'])
        sr = (a.fc_raw - a.realized) / a.ceiling
        si = (a.fc_iso - a.realized) / a.ceiling
        sl = (a.fc_lin - a.realized) / a.ceiling
        try: p = wilcoxon(si.abs(), sr.abs()).pvalue
        except Exception: p = float('nan')
        lp = int(round(np.log10(p))) if np.isfinite(p) and p > 0 else -999
        line('S_' + acq, [m1000(sr), m1000(si), m1000(sl),
                          m1000(a.realized / a.ceiling),
                          int(round(100 * float((si.abs() < sr.abs()).mean()))), lp])


def t():
    if not os.path.exists('probeT.csv'): return
    d = pd.read_csv('probeT.csv'); d = d[d.ceiling > 1e-9]
    rules = ('raw', 'lin', 'iso', 'auto', 'oracle')
    print('ORDER T rules: raw lin iso auto oracle', flush=True)
    for mode, m in d.groupby('mode'):
        cell = m.groupby(['assay', 'K'], as_index=False).median(numeric_only=True)
        a = cell.groupby('assay', as_index=False).median(numeric_only=True)
        s = {k: (a['fc_' + k] - a['realized']) / a['ceiling'] for k in rules}
        print('=== T %s assays %d rho %d drift %d ===' %
              (mode, len(a), m1000(a.spearman), m1000(a.drift)), flush=True)
        line('Tmed_' + mode, [m1000(s[k]) for k in rules])
        line('Tabs_' + mode, [m1000(s[k].abs()) for k in rules])
        for x, y in (('iso', 'raw'), ('auto', 'raw'), ('auto', 'iso'), ('auto', 'lin')):
            da, db = s[x].abs(), s[y].abs()
            try: p_ = wilcoxon(da, db).pvalue
            except Exception: p_ = float('nan')
            line('Tcmp_%s_%s_%s' % (mode, x, y),
                 [int(round(100 * float((da < db).mean()))),
                  int(round(np.log10(p_))) if np.isfinite(p_) and p_ > 0 else -999])
        pk = m.drop_duplicates(['assay', 'K', 'seed']).pick.value_counts(normalize=True)
        line('Tpick_' + mode, [int(round(100 * pk.get(k, 0.0))) for k in ('raw', 'lin', 'iso')])
    cell = d.groupby(['assay', 'mode', 'K'], as_index=False).median(numeric_only=True)
    gain = ((cell.fc_raw - cell.realized).abs() -
            (cell.fc_iso - cell.realized).abs()) / cell.ceiling
    ok = np.isfinite(gain) & np.isfinite(cell.drift)
    from scipy.stats import spearmanr as sp
    r = sp(cell.drift.abs()[ok], gain[ok])
    line('TDRIFT_vs_gain', [int(round(1000 * r.statistic)),
         int(round(np.log10(r.pvalue))) if r.pvalue > 0 else -999])


def h():
    """probeH rules at assay level, so every row of the main table shares one convention."""
    if not os.path.exists('probeH.csv'): return
    d = pd.read_csv('probeH.csv'); d = d[d.ceiling > 1e-9]
    a = assay_level(d, ['assay', 'frac', 'K'])
    rules = ('raw', 'iso', 'bin', 'tweed')
    s = {r: (a['fc_' + r] - a['realized']) / a['ceiling'] for r in rules}
    print('=== H assays %d ===' % len(a), flush=True)
    line('Hmed', [m1000(s[r]) for r in rules])
    line('Habs', [m1000(s[r].abs()) for r in rules])
    line('Habsmean', [int(round(1000 * float(s[r].abs().mean()))) for r in rules])
    for r in ('iso', 'bin', 'tweed'):
        da, db = s[r].abs(), s['raw'].abs()
        try: p_ = wilcoxon(da, db).pvalue
        except Exception: p_ = float('nan')
        line('Hcmp_%s_raw' % r, [int(round(100 * float((da < db).mean()))),
             int(round(np.log10(p_))) if np.isfinite(p_) and p_ > 0 else -999])
    line('Hover_pct', [int(round(100 * float((s[r] > 0).mean()))) for r in rules])


def loso():
    """Does the adaptive rule generalize to a kind of shift it never saw?

    fit_lambda in probeX holds out one assay at a time but trains on every split type,
    so the rule has seen the regime it is tested in. This holds out a whole split type:
    the proxy-to-weight mapping is fitted on four of them and scored on the fifth.
    """
    if not os.path.exists('probeX.csv'): return
    d = pd.read_csv('probeX.csv'); d = d[d.ceiling.abs() > 1e-9]
    d = d[d.cfrac == 0.30]
    cell = d.groupby(['assay', 'mode', 'K'], as_index=False).median(numeric_only=True)
    lams = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    cols = ['fc_%03d' % int(l * 100) for l in lams]
    print('=== LOSO adaptive rule ===', flush=True)
    for proxy in ('ks', 'beyond', 'mshift', 'topshift'):
        rows = []
        for held in cell['mode'].unique():
            tr = cell[cell['mode'] != held]
            te = cell[cell['mode'] == held]
            if len(tr) < 50 or len(te) == 0:
                continue
            v = tr[proxy].dropna()
            qs = np.quantile(v, [1/3, 2/3]) if len(v) else [0.0, 0.0]
            best = {}
            for b in range(3):
                lo = -np.inf if b == 0 else qs[b - 1]
                hi = np.inf if b == 2 else qs[b]
                sl = tr[(tr[proxy] > lo) & (tr[proxy] <= hi)]
                if len(sl) < 10:
                    best[b] = 1.0; continue
                sc = [np.mean(np.abs((sl[c] - sl.realized) / sl.ceiling)) for c in cols]
                best[b] = float(lams[int(np.argmin(sc))])
            e_ad, e_iso, e_raw = [], [], []
            for _, r in te.iterrows():
                x = r[proxy]
                b = 0 if not np.isfinite(x) or x <= qs[0] else (1 if x <= qs[1] else 2)
                c = 'fc_%03d' % int(best[b] * 100)
                e_ad.append(abs((r[c] - r.realized) / r.ceiling))
                e_iso.append(abs((r['fc_100'] - r.realized) / r.ceiling))
                e_raw.append(abs((r['fc_000'] - r.realized) / r.ceiling))
            rows.append((held, m1000(e_ad), m1000(e_iso), m1000(e_raw), len(e_ad)))
        for held, a, i_, r_, n in rows:
            print('LOSO_%s_%s adapt %d iso %d raw %d n %d' % (proxy, held, a, i_, r_, n), flush=True)
        if rows:
            print('LOSO_%s_mean adapt %d iso %d raw %d' % (proxy,
                  int(round(np.mean([x[1] for x in rows]))),
                  int(round(np.mean([x[2] for x in rows]))),
                  int(round(np.mean([x[3] for x in rows])))), flush=True)

def z():
    if not os.path.exists('probeZ.csv'): return
    d = pd.read_csv('probeZ.csv'); d = d[d.ceiling.abs() > 1e-9]
    print('ORDER Z lambdas: 0 0.5 1', flush=True)
    for mode, m in d.groupby('mode'):
        cell = m.groupby(['assay', 'K'], as_index=False).median(numeric_only=True)
        a = cell.groupby('assay', as_index=False).median(numeric_only=True)
        print('=== Z %s assays %d rho %d ===' % (mode, len(a), m1000(a.spearman)), flush=True)
        line('Zmed_' + mode, [m1000((a['fc_%03d' % c] - a.realized) / a.ceiling)
                              for c in (0, 50, 100)])
        line('Zabs_' + mode, [m1000(((a['fc_%03d' % c] - a.realized) / a.ceiling).abs())
                              for c in (0, 50, 100)])

if __name__ == '__main__':
    print('ORDER rules: raw lin iso cviso tailiso', flush=True)
    print('S_<acq>: raw_med iso_med lin_med captured win% log10p', flush=True)
    for f in (q, h, r, s_, t, loso, z):
        try: f()
        except Exception as e: print('FAIL', f.__name__, type(e).__name__, e, flush=True)
    print('COMPACT_DONE', flush=True)
