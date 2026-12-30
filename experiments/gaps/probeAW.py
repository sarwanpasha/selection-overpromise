"""Probe AW -- the assay funnel, with the count removed by each filter.

Every number in the paper that is reported over a subset of ProteinGym passes the
assays through the same filters.  This probe applies them one at a time and reports
how many assays survive each, and which assays each one removes, so the flow diagram
in the text can be checked against the code.

Usage: probeAW.py <assay_dir>
"""
import os, sys, glob, json, hashlib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probeAC import CALIB, TRFRAC
from probeAQ import ROWCAP

WORKERS = int(os.environ.get('PROBEAW_WORKERS', '8'))
STEPS = ('files', 'readable', 'rows>=200', 'parsed>=200', 'finite>=200', 'varying',
         'singles>=300', 'split_ok', 'calib_ok', 'ceiling_ok', 'campaign_ok')


def one(f):
    import pandas as pd
    from probeR import parse_multi, featurize_multi
    name = os.path.basename(f)
    r = dict(assay=name, stop=None)
    try:
        df = pd.read_csv(f)
    except Exception as e:
        r['stop'] = 'readable'; r['why'] = type(e).__name__; return r
    sc = 'DMS_score' if 'DMS_score' in df.columns else df.columns[-1]
    mc = 'mutant' if 'mutant' in df.columns else df.columns[0]
    r['n_rows'] = int(len(df))
    if len(df) > ROWCAP:
        df = df.sample(ROWCAP, random_state=0)
    if len(df) < 200:
        r['stop'] = 'rows>=200'; return r
    groups, keep = [], []
    for i, mm in enumerate(df[mc].astype(str).values):
        g = parse_multi(mm)
        if g is not None:
            groups.append(g); keep.append(i)
    r['n_parsed'] = len(groups)
    if len(groups) < 200:
        r['stop'] = 'parsed>=200'; return r
    y = pd.to_numeric(df[sc].values[keep], errors='coerce').astype(float)
    positions = sorted({s[1] for g in groups for s in g})
    X = featurize_multi(groups, positions)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    groups = [g for g, k in zip(groups, ok) if k]; y = y[ok]
    r['n_finite'] = int(len(y))
    if len(y) < 200:
        r['stop'] = 'finite>=200'; return r
    if y.std() < 1e-9:
        r['stop'] = 'varying'; return r
    nsub = np.array([len(g) for g in groups])
    ns = int((nsub == 1).sum()); r['n_singles'] = ns; r['n_multi'] = int((nsub > 1).sum())
    if ns < 300:
        r['stop'] = 'singles>=300'; return r
    cut = int(round(TRFRAC * ns)); ntr, nte = cut, ns - cut
    r['n_tr'] = ntr; r['n_te'] = nte
    if ntr < 150 or nte < 100:
        r['stop'] = 'split_ok'; return r
    ncal = max(50, int(round(CALIB * ntr)))
    if ntr - ncal < 80:
        r['stop'] = 'calib_ok'; return r
    yv = np.sort(y[nsub == 1])
    r['ceiling20'] = float(yv[-20:].mean() - np.median(yv[:cut]))
    if abs(r['ceiling20']) < 1e-9:
        r['stop'] = 'ceiling_ok'; return r
    r['campaign_ok'] = bool(ns >= 600)
    if ns < 600:
        r['stop'] = 'campaign_ok'
    return r


if __name__ == '__main__':
    import pandas as pd
    from multiprocessing import Pool
    files = sorted(glob.glob(os.path.join(sys.argv[1], '*.csv')))
    print('files %d' % len(files), flush=True)
    with Pool(WORKERS) as pool:
        rows = pool.map(one, files)
    df = pd.DataFrame(rows); df.to_csv('probeAW_funnel.csv', index=False)
    L = []
    def emit(s):
        L.append(s); print(s, flush=True)
    alive = len(df)
    emit('AWfunnel files %d' % alive)
    for s in STEPS[1:]:
        lost = df[df.stop == s]
        alive -= len(lost)
        emit('AWfunnel %s removed %d left %d%s' % (
            s, len(lost), alive,
            ('' if not len(lost) else ' | ' + ','.join(sorted(lost.assay.str[:28])[:6]))))
    keep = df[df.stop.isna()]
    emit('AWkept static %d campaign %d' % (int((df.stop.isna() | (df.stop == 'campaign_ok')).sum()),
                                           len(keep)))
    emit('AWsizes median rows %d parsed %d singles %d multi %d' % (
        int(df.n_rows.median()), int(df.n_parsed.median(skipna=True)),
        int(df.n_singles.median(skipna=True)), int(df.n_multi.median(skipna=True))))
    emit('AWMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])
    print('PROBE_AW_DONE', flush=True)
