"""Quartiles for Figure 1: the shortfall within accuracy and tail-compression strata.

Reads the per-cell output of the first experiment (probeC.csv: one row per assay and
training fraction) and the tail-compression index per assay (tailcomp.csv), and prints
the median and quartiles of the normalized shortfall in each stratum of Tables 9 and
10, x1000, with a checksum.
"""
import sys, hashlib
import numpy as np
import pandas as pd

L = []
def emit(s):
    L.append(s); print(s, flush=True)
g = lambda v: int(round(1000 * float(v)))

c = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'probeC.csv')
t = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else 'tailcomp.csv')
t.columns = ['assay', 'tau']
c['assay'] = c.assay.astype(str).str.replace('.csv', '', regex=False)
t['assay'] = t.assay.astype(str).str.replace('.csv', '', regex=False)
c = c[c.ceiling > 1e-9].copy()
c['s'] = (c.predicted - c.realized) / c.ceiling
c = c.merge(t, on='assay', how='left')
emit('F1 cells %d assays %d tau_missing %d s_med %d colmatch %d' % (
    len(c), c.assay.nunique(), int(c.tau.isna().sum()), g(c.s.median()),
    int(np.allclose(c.s, c.shortfall, atol=1e-6)) if 'shortfall' in c.columns else -1))

def strata(col, edges, tag):
    for lo, hi in zip(edges[:-1], edges[1:]):
        sl = c[(c[col] >= lo) & (c[col] < hi)]
        v = sl.s.dropna().values
        if len(v) < 3:
            emit('F1_%s %d %d n %d' % (tag, g(lo), g(hi), len(v))); continue
        emit('F1_%s %d %d n %d med %d q25 %d q75 %d rho %d under %d' % (
            tag, g(lo), g(hi), len(v), g(np.median(v)), g(np.percentile(v, 25)), g(np.percentile(v, 75)),
            g(sl.spearman.median()), round(100 * float((v < 0).mean()))))
strata('spearman', [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001], 'rho')
strata('tau', [0.0, 0.60, 0.75, 0.90, 1.05, 1.40, 99.0], 'tau')
ok = c.tau.notna() & c.s.notna()
from scipy.stats import spearmanr
r = spearmanr(c.tau[ok], c.s[ok])
emit('F1_corr %d log10p %d' % (g(r.statistic), int(np.floor(np.log10(max(r.pvalue, 1e-300))))))
emit('F1MD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])
