"""Probe AQ -- isotonic with a linear tail as the default recalibration, everywhere.

The tail-linear estimator is isotonic regression of fitness on the score below the
80th percentile of calibration scores and a least-squares line above it.  This probe
reruns every ProteinGym experiment with it as a first-class forecast and as the
default of the guarded pilot rule.

  static    twelve splits per assay
            f10 f30 f60   random splits at training fractions 0.1, 0.3, 0.6 (Table 1)
            rand pos aa low multi   the five splits of the shift table
            m12 m13       trained on single substitutions, tested on doubles / on 3+
            mix           trained on singles and half of the multiples, tested on the rest
            mm            multiples only, split at random
            with pilot sizes 5, 10, 20, 40, 80 on the five shift splits (20 elsewhere)
  campaign  four rounds with refitting; every forecast fixed before its batch is measured
  fam       ridge, deep ensemble, boosting, random forest, nearest neighbors

Forecasts: raw, lin, iso, tl, tlc (tl held constant beyond the largest calibration
score), the pilot members of Probe AD, giso (guarded rule with
isotonic as default), gtl (guarded rule with tail-linear as default), oracle.
Usage: probeAQ.py <assay_dir> static|campaign|fam      probeAQ.py report <kind> <csv>
"""
import os, sys, json, glob, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from probeAC import linfit, KS_LIST, CALIB, TRFRAC
from probeAD import member_predict, folds

WORKERS = int(os.environ.get('PROBEAQ_WORKERS', '8'))
ROWCAP = int(os.environ.get('PROBEAQ_ROWCAP', '20000'))
SEEDS = 5
SHIFT = ('rand', 'pos', 'aa', 'low', 'multi')
FRACM = {'f10': 0.1, 'f30': 0.3, 'f60': 0.6}
EXTRA = ('m12', 'm13', 'mix', 'mm')
MODES = tuple(FRACM) + SHIFT + EXTRA
PILOTS = (5, 10, 20, 40, 80)
BASEM = ('raw', 'lin', 'iso', 'tl', 'tlc')
PILM = ('tr_aff', 'pil_lin', 'pil_iso', 'pool')
G_ISO = ('raw', 'iso') + PILM
G_TL = ('raw', 'tl') + PILM
METHODS = BASEM + PILM + ('giso', 'gtl', 'oracle')
B = 1000


def taillin(x, y, iso_fit):
    x = np.asarray(x, float); y = np.asarray(y, float)
    g = iso_fit(x, y); thr = np.quantile(x, 0.8); m = x >= thr
    if m.sum() < 8 or np.ptp(x[m]) < 1e-12:
        return g
    t = linfit(x[m], y[m])
    return lambda v: np.where(np.asarray(v, float) >= thr, t(v), g(v))


def guarded(err, w, members, default):
    m = len(w); sw = max(float(w.sum()), 1e-12)
    score = {k: float((w * err[k]).sum() / sw) for k in members}
    best = min(members, key=lambda k: score[k])
    if best == default:
        return default
    d = w * (err[default] - err[best]) * (m / sw)
    se = float(d.std(ddof=1)) / np.sqrt(m) if m > 1 else np.inf
    return best if float(d.mean()) > se else default


def forecasts2(iso_fit, pc, yc, sp, yp, se, ye, rng):
    """All forecasts at the scores `se`, using calibration (pc, yc) and pilot (sp, yp)."""
    pc = np.asarray(pc, float); yc = np.asarray(yc, float)
    def safe(fn, q):
        try:
            v = np.asarray(fn(q), float)
            return np.where(np.isfinite(v), v, q)
        except Exception:
            return np.asarray(q, float)
    try:
        g_cal = iso_fit(pc, yc); g_cal(pc[:2])
    except Exception:
        g_cal = lambda v: np.asarray(v, float)
    try:
        g_tl = taillin(pc, yc, iso_fit); g_tl(pc[:2])
    except Exception:
        g_tl = g_cal
    g_lin = linfit(pc, yc)
    top = float(pc.max())
    fixed = {'raw': lambda q: np.asarray(q, float), 'lin': g_lin, 'iso': g_cal, 'tl': g_tl,
             'tlc': lambda q: g_tl(np.minimum(np.asarray(q, float), top))}
    out = {k: safe(fixed[k], se) for k in BASEM}
    m = len(yp)
    if m == 0:
        for k in PILM + ('giso', 'gtl'):
            out[k] = out['iso'] if k != 'gtl' else out['tl']
    else:
        for k in PILM:
            out[k] = member_predict(iso_fit, k, pc, yc, g_cal, sp, yp, se)
        err = {k: (yp - safe(fixed[k], sp)) ** 2 for k in ('raw', 'iso', 'tl')}
        for k in PILM:
            err[k] = np.zeros(m)
        for ho in folds(m, rng):
            tr = np.setdiff1d(np.arange(m), ho)
            for k in PILM:
                p = member_predict(iso_fit, k, pc, yc, g_cal, sp[tr], yp[tr], sp[ho])
                err[k][ho] = (yp[ho] - p) ** 2
        allsc = np.concatenate([sp, se])
        w = (np.searchsorted(np.sort(allsc), sp, side='right') / float(len(allsc))) ** 2
        out['giso'] = out[guarded(err, w, G_ISO, 'iso')]
        out['gtl'] = out[guarded(err, w, G_TL, 'tl')]
    try:
        v = np.asarray(iso_fit(se, ye)(se), float)
        out['oracle'] = np.where(np.isfinite(v), v, se)
    except Exception:
        out['oracle'] = np.asarray(ye, float)
    return out


def load_assay(f, singles_only=False):
    import pandas as pd
    from probeR import parse_multi, featurize_multi
    df = pd.read_csv(f)
    sc = 'DMS_score' if 'DMS_score' in df.columns else df.columns[-1]
    mc = 'mutant' if 'mutant' in df.columns else df.columns[0]
    if len(df) > ROWCAP:
        df = df.sample(ROWCAP, random_state=0)
    groups, keep = [], []
    for i, mm in enumerate(df[mc].astype(str).values):
        g = parse_multi(mm)
        if g is not None and (not singles_only or len(g) == 1):
            groups.append(g); keep.append(i)
    if len(groups) < 200:
        return None
    y = pd.to_numeric(df[sc].values[keep], errors='coerce').astype(float)
    positions = sorted({s[1] for g in groups for s in g})
    X = featurize_multi(groups, positions)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    groups = [g for g, k in zip(groups, ok) if k]
    return X[ok], y[ok], groups


KIND = {}
def run_one(f):
    try:
        return KIND['fn'](f)
    except Exception as e:
        print('FAILED', os.path.basename(f), type(e).__name__, e, flush=True)
        return []


def _static(f):
    from probeE import ridge_fit, predict
    from probeH import tail_index, iso_fit
    name = os.path.basename(f)
    L = load_assay(f)
    if L is None:
        return []
    Xall, yall, groups = L
    if len(yall) < 200 or yall.std() < 1e-9:
        return []
    nsub = np.array([len(g) for g in groups])
    pos_of = np.array([g[0][1] for g in groups]); aa_of = np.array([g[0][2] for g in groups])
    si = np.where(nsub == 1)[0]; mi = np.where(nsub > 1)[0]
    d2 = np.where(nsub == 2)[0]; d3 = np.where(nsub >= 3)[0]
    tau = tail_index(yall); out = []
    for mode in MODES:
        need_s = 200 if mode in ('multi', 'm12', 'm13', 'mix') else (0 if mode == 'mm' else 300)
        if len(si) < need_s:
            continue
        if (mode == 'multi' and len(mi) < 100) or (mode == 'm12' and len(d2) < 100) or \
           (mode == 'm13' and len(d3) < 100) or (mode == 'mix' and len(mi) < 200) or (mode == 'mm' and len(mi) < 300):
            continue
        for seed in range(SEEDS):
            try:
                rng = np.random.RandomState(1000 * seed + 11)
                if mode == 'multi':
                    tr, te = si.copy(), mi.copy(); rng.shuffle(tr)
                elif mode == 'm12':
                    tr, te = si.copy(), d2.copy(); rng.shuffle(tr)
                elif mode == 'm13':
                    tr, te = si.copy(), d3.copy(); rng.shuffle(tr)
                elif mode == 'mix':
                    o = mi.copy(); rng.shuffle(o); h = len(o) // 2
                    tr = np.concatenate([si, o[:h]]); te = o[h:]; rng.shuffle(tr)
                elif mode == 'mm':
                    o = mi.copy(); rng.shuffle(o); h = len(o) // 2
                    tr, te = o[:h], o[h:]
                elif mode in FRACM or mode == 'rand':
                    o = si.copy(); rng.shuffle(o)
                    cut = int(round(FRACM.get(mode, TRFRAC) * len(o)))
                    tr, te = o[:cut], o[cut:]
                elif mode == 'pos':
                    up = np.unique(pos_of[si]); rng.shuffle(up)
                    kp = set(up[:max(1, int(round(TRFRAC * len(up))))].tolist())
                    inz = np.array([p in kp for p in pos_of[si]]); tr, te = si[inz], si[~inz]
                elif mode == 'aa':
                    ua = np.unique(aa_of[si]); rng.shuffle(ua)
                    ka = set(ua[:max(1, int(round(TRFRAC * len(ua))))].tolist())
                    inz = np.array([a in ka for a in aa_of[si]]); tr, te = si[inz], si[~inz]
                else:
                    o = si[np.argsort(yall[si])]; cut = int(round(0.6 * len(o)))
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
                perm = np.random.RandomState(7919 * seed + 3).permutation(len(te))
                for m in (PILOTS if mode in SHIFT else (20,)):
                    if len(te) - m < 60:
                        continue
                    pil, ev = perm[:m], perm[m:]
                    fc = forecasts2(iso_fit, pc, yc, pt[pil], yte[pil], pt[ev], yte[ev],
                                    np.random.RandomState(31 * seed + m))
                    pe, ye = pt[ev], yte[ev]
                    for K in KS_LIST:
                        if K > len(ye):
                            continue
                        top = np.argsort(-pe)[:K]
                        ceiling = float(np.sort(ye)[-K:].mean() - base)
                        if abs(ceiling) < 1e-9:
                            continue
                        row = dict(assay=name, mode=mode, seed=seed, K=K, m=m, tau=tau,
                                   ceiling=ceiling, realized=float(ye[top].mean() - base))
                        for k in METHODS:
                            v = float(np.mean(fc[k][top]) - base)
                            row['fc_' + k] = v if np.isfinite(v) else None
                        out.append(row)
            except Exception as e:
                print('  fit-fail', name, mode, seed, type(e).__name__, e, flush=True)
    return out


ROUNDS, CK, CPILOT, INIT = 4, 20, 20, 0.15
def _campaign(f):
    from scipy.stats import spearmanr
    from probeE import ridge_fit, predict
    from probeH import iso_fit
    name = os.path.basename(f)
    L = load_assay(f, singles_only=True)
    if L is None:
        return []
    X, y, _ = L; n = len(y)
    if n < 600 or y.std() < 1e-9:
        return []
    out = []
    for seed in range(SEEDS):
        rng = np.random.RandomState(4000 + seed)
        perm = rng.permutation(n); n0 = max(150, int(round(INIT * n)))
        measured = list(perm[:n0]); cand = list(perm[n0:])
        for rnd in range(1, ROUNDS + 1):
            if len(cand) < CPILOT + CK + 60:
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
                c = np.array(cand); pt, _ = predict(X[c], w, ym, mu, A_inv, s2)
                if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                    break
                order = rng.permutation(len(c)); pil, ev = order[:CPILOT], order[CPILOT:]
                fc = forecasts2(iso_fit, pc, yc, pt[pil], y[c[pil]], pt[ev], y[c[ev]],
                                np.random.RandomState(97 * seed + rnd))
                pe, ye = pt[ev], y[c[ev]]; top = np.argsort(-pe)[:CK]
                base = float(np.median(yf)); ceiling = float(np.sort(ye)[-CK:].mean() - base)
                if abs(ceiling) > 1e-9:
                    row = dict(assay=name, mode='camp', seed=seed, K=CK, m=rnd, ceiling=ceiling,
                               realized=float(ye[top].mean() - base))
                    for k in METHODS:
                        v = float(np.mean(fc[k][top]) - base)
                        row['fc_' + k] = v if np.isfinite(v) else None
                    out.append(row)
                chosen = set(c[ev][top].tolist()) | set(c[pil].tolist())
                measured = measured + sorted(chosen)
                cand = [i for i in cand if i not in chosen]
            except Exception as e:
                print('  round-fail', name, seed, rnd, type(e).__name__, e, flush=True)
                break
    return out


FAMS = ('ridge', 'ens', 'hgb', 'rf', 'knn')
def _fam(f):
    from scipy.stats import spearmanr
    from probeE import ridge_fit, predict
    from probeH import iso_fit
    from probeAI import hgb_fit, ens_fit
    from probeAJ import rf_fit, knn_fit
    name = os.path.basename(f)
    L = load_assay(f, singles_only=True)
    if L is None:
        return []
    X, y, _ = L; n = len(y)
    if n < 300 or y.std() < 1e-9:
        return []
    out = []
    for seed in range(3):
        rng = np.random.RandomState(1000 * seed + 11)
        o = rng.permutation(n); cut = int(round(TRFRAC * n)); tr, te = o[:cut], o[cut:]
        ncal = max(50, int(round(CALIB * len(tr))))
        if len(tr) - ncal < 80 or len(te) < 100:
            continue
        fit_i, cal_i = tr[:-ncal], tr[-ncal:]
        Xf, yf, Xc, yc, Xt, yt = X[fit_i], y[fit_i], X[cal_i], y[cal_i], X[te], y[te]
        if yf.std() < 1e-9 or yc.std() < 1e-9:
            continue
        base = float(np.median(yf))
        def ridge():
            w, ym, mu, lam, A_inv, s2 = ridge_fit(Xf, yf)
            return lambda Z: predict(Z, w, ym, mu, A_inv, s2)[0]
        for k in FAMS:
            try:
                fn = {'ridge': ridge, 'ens': lambda: ens_fit(Xf, yf, seed), 'hgb': lambda: hgb_fit(Xf, yf, seed),
                      'rf': lambda: rf_fit(Xf, yf, seed), 'knn': lambda: knn_fit(Xf, yf, seed)}[k]()
                pc = np.asarray(fn(Xc), float); pt = np.asarray(fn(Xt), float)
                fc = forecasts2(iso_fit, pc, yc, pt[:0], yt[:0], pt, yt, rng)
            except Exception as e:
                print('  fam-fail', name, k, type(e).__name__, e, flush=True); continue
            for K in KS_LIST:
                top = np.argsort(-pt)[:K]; ceiling = float(np.sort(yt)[-K:].mean() - base)
                if abs(ceiling) < 1e-9:
                    continue
                row = dict(assay=name, mode=k, seed=seed, K=K, m=0, ceiling=ceiling,
                           realized=float(yt[top].mean() - base))
                for q in BASEM:
                    row['fc_' + q] = float(np.mean(fc[q][top]) - base)
                out.append(row)
    return out


# ---------------------------------------------------------------- reporting
def gi(v):
    return int(round(1000 * float(v)))


def boot(vals, stat, rng):
    vals = np.asarray(vals, float); vals = vals[np.isfinite(vals)]
    if len(vals) < 3:
        return (-9999, -9999, -9999)
    idx = rng.randint(0, len(vals), (B, len(vals)))
    bs = np.array([stat(vals[i]) for i in idx])
    return gi(stat(vals)), gi(np.percentile(bs, 2.5)), gi(np.percentile(bs, 97.5))


def assay_gaps(sl, methods, keys=('assay',)):
    cell = sl.groupby(list(keys) + ['K'], as_index=False).median(numeric_only=True)
    a = cell.groupby(list(keys), as_index=False).median(numeric_only=True)
    return {k: ((a['fc_' + k] - a.realized) / a.ceiling) for k in methods if 'fc_' + k in a.columns}


def versus(x, y):
    from scipy.stats import wilcoxon
    ok = x.notna() & y.notna()
    if ok.sum() < 3:
        return 'na'
    win = int(round(100 * float((x[ok].abs() < y[ok].abs()).mean())))
    los = int(round(100 * float((x[ok].abs() > y[ok].abs()).mean())))
    try:
        p = float(wilcoxon(x[ok].abs(), y[ok].abs()).pvalue)
    except Exception:
        p = 1.0
    if not np.isfinite(p):
        p = 1.0
    return '%d/%d %d' % (win, los, int(np.floor(np.log10(max(p, 1e-300)))))


def report(kind, df):
    L = []
    def emit(s):
        L.append(s); print(s, flush=True)
    rng = np.random.RandomState(0)
    d = df[df.ceiling.abs() > 1e-9]
    med = lambda v: gi(np.nanmedian(np.asarray(v, float)))
    if kind == 'static':
        sl = d[d['mode'].isin(list(FRACM))]
        g = assay_gaps(sl, BASEM, keys=('assay', 'mode'))
        ga = assay_gaps(sl.assign(mode='f'), BASEM)
        emit('AQt1 n %d' % len(ga['raw']))
        for k in BASEM:
            s = ga[k]
            line = 'AQt1_%s med %d %d %d | mabs %d %d %d | dabs %d %d %d | over %d' % (
                (k,) + boot(s, np.median, rng) + boot(s.abs(), np.mean, rng) + boot(s.abs(), np.median, rng)
                + (int(round(100 * float((s > 0).mean()))),))
            if k != 'raw':
                line += ' | win %d %d %d | vraw %s' % (boot((s.abs() < ga['raw'].abs()).astype(float), np.mean, rng) + (versus(s, ga['raw']),))
            emit(line)
        emit('AQt1_tl_vs_iso %s | tl_vs_lin %s' % (versus(ga['tl'], ga['iso']), versus(ga['tl'], ga['lin'])))
        for mode in MODES:
            ms = sorted(d[d['mode'] == mode].m.unique())
            for m in ms:
                sl = d[(d['mode'] == mode) & (d.m == m)]
                g = assay_gaps(sl, METHODS)
                emit('AQabs %s %d n %d : %s' % (mode, m, len(g['raw']), ' '.join(str(med(g[k].abs())) for k in METHODS)))
                if m == 20:
                    emit('AQci %s : %s' % (mode, ' | '.join('%s %d %d %d' % ((k,) + boot(g[k].abs(), np.median, rng)) for k in ('raw', 'iso', 'tl', 'giso', 'gtl', 'oracle'))))
                    emit('AQsgn %s : %s | over %s' % (mode, ' '.join(str(med(g[k])) for k in ('raw', 'iso', 'tl', 'gtl')),
                                                     ' '.join(str(int(round(100 * float((g[k] > 0).mean())))) for k in ('raw', 'iso', 'tl', 'gtl'))))
                    emit('AQwin %s : gtl-raw %s | gtl-iso %s | gtl-tl %s | gtl-giso %s | tl-iso %s | tl-raw %s' % (
                        mode, versus(g['gtl'], g['raw']), versus(g['gtl'], g['iso']), versus(g['gtl'], g['tl']),
                        versus(g['gtl'], g['giso']), versus(g['tl'], g['iso']), versus(g['tl'], g['raw'])))
        for m in PILOTS:
            sl = d[d['mode'].isin(list(SHIFT)) & (d.m == m)]
            g = assay_gaps(sl, METHODS, keys=('assay', 'mode'))
            emit('AQpool %d n %d : %s | gtl-raw %s | gtl-iso %s | gtl-tl %s' % (
                m, len(g['raw']), ' '.join('%s %d %d %d' % ((k,) + boot(g[k].abs(), np.median, rng)) for k in ('raw', 'iso', 'tl', 'giso', 'gtl')),
                versus(g['gtl'], g['raw']), versus(g['gtl'], g['iso']), versus(g['gtl'], g['tl'])))
    elif kind == 'campaign':
        for rnd in sorted(d.m.unique()) + [0]:
            sl = d if rnd == 0 else d[d.m == rnd]
            g = assay_gaps(sl, METHODS, keys=('assay', 'm') if rnd == 0 else ('assay',))
            emit('AQcamp %d n %d : %s' % (rnd, len(g['raw']), ' | '.join('%s %d %d %d' % ((k,) + boot(g[k].abs(), np.median, rng)) for k in ('raw', 'iso', 'tl', 'giso', 'gtl', 'oracle'))))
            emit('AQcampsgn %d : %s | over %s | tl-raw %s | tl-iso %s | gtl-tl %s | gtl-raw %s' % (
                rnd, ' '.join(str(med(g[k])) for k in ('raw', 'iso', 'tl', 'gtl')),
                ' '.join(str(int(round(100 * float((g[k] > 0).mean())))) for k in ('raw', 'iso', 'tl', 'gtl')),
                versus(g['tl'], g['raw']), versus(g['tl'], g['iso']), versus(g['gtl'], g['tl']), versus(g['gtl'], g['raw'])))
    else:
        for k in FAMS:
            g = assay_gaps(d[d['mode'] == k], BASEM)
            emit('AQfam %s n %d : sgn %s | abs %s | over %s | tl-raw %s | tl-iso %s' % (
                k, len(g['raw']), ' '.join('%d %d %d' % boot(g[q], np.median, rng) for q in ('raw', 'iso', 'tl')),
                ' '.join('%d %d %d' % boot(g[q].abs(), np.median, rng) for q in ('raw', 'iso', 'tl')),
                ' '.join(str(int(round(100 * float((g[q] > 0).mean())))) for q in ('raw', 'iso', 'tl')),
                versus(g['tl'], g['raw']), versus(g['tl'], g['iso'])))
    emit('AQMD5_%s ' % kind + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])
    open('probeAQ_%s_report.txt' % kind, 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    import pandas as pd
    from multiprocessing import Pool
    if sys.argv[1] == 'report':
        report(sys.argv[2], pd.read_csv(sys.argv[3])); print('PROBE_AQ_DONE', flush=True); sys.exit(0)
    kind = sys.argv[2]
    KIND['fn'] = {'static': _static, 'campaign': _campaign, 'fam': _fam}[kind]
    fn = run_one
    OUT = 'probeAQ_%s.csv' % kind
    files = sorted(glob.glob(os.path.join(sys.argv[1], '*.csv')))
    JL = 'probeAQ_%s_rows.jsonl' % kind
    done = set()
    if os.path.exists(JL):
        for line in open(JL):
            try: done.add(json.loads(line)['assay'])
            except Exception: pass
    todo = [f for f in files if os.path.basename(f) not in done]
    print('probeAQ %s %d files, todo %d, workers %d' % (kind, len(files), len(todo), WORKERS), flush=True)
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(fn, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush()
            if i % 20 == 0 or i == len(todo):
                print('  probeAQ %s %d/%d' % (kind, i, len(todo)), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AQ %s ===' % kind, flush=True)
    try:
        report(kind, df)
    except Exception as e:
        import traceback; traceback.print_exc(); print('REPORT FAIL', flush=True)
    print('PROBE_AQ_%s_DONE' % kind.upper(), flush=True)
