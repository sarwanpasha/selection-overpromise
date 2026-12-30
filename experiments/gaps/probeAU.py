"""Probe AU -- best-of-n within a prompt, and a second reward model family.

The deployed alignment setting is best-of-n inside one prompt: n responses are
sampled, the reward model picks one, and its reward is read as a forecast of that
response's quality.  A reward model scored on one absolute scale across prompts
underpromises here, because the quantity being selected on is the reward within a
prompt while the recalibration map is fitted across prompts.  The conditional mean
that the tower property needs is E[y | s, prompt], not E[y | s].

Forecasts at the selected responses, all fitted on calibration prompts only and all
using quantities available before the pick is rated:

  raw     the affinely calibrated reward
  iso     global isotonic in the reward
  tl      global tail-linear in the reward
  pcr     prompt-conditional ridge on (iso(s), s - sbar, sbar, n)
  pciso   isotonic in the within-prompt deviation added to isotonic in the prompt mean
  pctl    tail-linear in the within-prompt deviation added to isotonic in the prompt mean
  orc     the same prompt-conditional ridge fitted on the evaluation prompts themselves,
          an upper bound on what any such correction can remove

Models: any sequence-classification reward model.  PROBEAU_LM selects it; both the
chat-template reward models and the question-answer pair models are handled.

Usage: probeAU.py [score|run|report]
"""
import os, sys, json, hashlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probeAP as ap

LM = os.environ.get('PROBEAU_LM', 'OpenAssistant/reward-model-deberta-v3-large-v2')
TAG = LM.split('/')[-1]
DATA = os.environ.get('PROBEAU_DATA', 'rewardlm')
SEEDS = int(os.environ.get('PROBEAU_SEEDS', '20'))
NS = (2, 4, 8)
ATTR = ap.ATTR
METHODS = ('raw', 'iso', 'tl', 'pcr', 'pciso', 'pctl', 'orc')
OUT = os.environ.get('PROBEAU_OUT', 'probeAU.csv')


def score_pairs(name, df, lm=LM, tag=None):
    """Reward for every (prompt, response); caches to a .npy next to the data."""
    tag = tag or lm.split('/')[-1]
    fs = os.path.join(DATA, '%s_%s_%d_s.npy' % (name, tag, len(df)))
    if os.path.exists(fs):
        return np.load(fs)
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(int(os.environ.get('PROBEAU_THREADS', '16')))
    tok = AutoTokenizer.from_pretrained(lm)
    model = AutoModelForSequenceClassification.from_pretrained(lm, torch_dtype=torch.float32)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.pad_token_id = tok.pad_token_id
    pairwise = getattr(tok, 'chat_template', None) is None
    P = [str(p) for p in df.prompt.values]; R = [str(r) for r in df.response.values]
    if not pairwise:
        tok.padding_side = 'left'
        texts = []
        for p, r in zip(P, R):
            pi = tok(p, add_special_tokens=False)['input_ids'][-160:]
            ri = tok(r, add_special_tokens=False)['input_ids'][:256]
            texts.append(tok.apply_chat_template(
                [{'role': 'user', 'content': tok.decode(pi)},
                 {'role': 'assistant', 'content': tok.decode(ri)}], tokenize=False))
        order = np.argsort([len(t) for t in texts])
    else:
        order = np.argsort([len(p) + len(r) for p, r in zip(P, R)])
    S = np.zeros(len(df), dtype=np.float32); bs = 16
    with torch.no_grad():
        for i in range(0, len(df), bs):
            ix = order[i:i + bs]
            if pairwise:
                enc = tok([P[j] for j in ix], [R[j] for j in ix], return_tensors='pt',
                          padding=True, truncation=True, max_length=512)
            else:
                enc = tok([texts[j] for j in ix], return_tensors='pt', padding=True,
                          truncation=True, max_length=520, add_special_tokens=False)
            S[ix] = model(**enc).logits[:, 0].float().numpy()
            if (i // bs) % 25 == 0:
                print('  score %s %s %d/%d' % (name, tag, i, len(df)), flush=True)
    np.save(fs, S)
    return S


def _ridge(Z, y, lams=(1e-2, 1e-1, 1.0, 10.0, 100.0)):
    Z = np.asarray(Z, float); y = np.asarray(y, float)
    mu, sd = Z.mean(0), Z.std(0) + 1e-9
    Zs = (Z - mu) / sd; ym = y.mean(); n = len(y); cut = max(10, int(0.8 * n))
    best = None
    G = Zs[:cut].T @ Zs[:cut]; b = Zs[:cut].T @ (y[:cut] - ym)
    for lam in lams:
        try:
            w = np.linalg.solve(G + lam * np.eye(Zs.shape[1]), b)
        except Exception:
            continue
        e = float(((Zs[cut:] @ w + ym - y[cut:]) ** 2).mean()) if cut < n else 0.0
        if best is None or e < best[0]:
            best = (e, lam)
    lam = best[1] if best else 1.0
    w = np.linalg.solve(Zs.T @ Zs + lam * np.eye(Zs.shape[1]), Zs.T @ (y - ym))
    return lambda Q: ((np.asarray(Q, float) - mu) / sd) @ w + ym


def prompt_features(s, pid, giso):
    """Per-response features available before the pick is rated."""
    d = pd.DataFrame(dict(p=pid, s=s))
    sbar = d.groupby('p').s.transform('mean').values
    nn = d.groupby('p').s.transform('size').values.astype(float)
    return np.c_[giso(s), s - sbar, sbar, nn], sbar


def one_seed(S, df, attr, seed):
    from scipy.stats import spearmanr
    y = df[attr].values.astype(float); pid = df.pid.values
    rng = np.random.RandomState(1000 * seed + 17)
    up = rng.permutation(np.unique(pid)); a, b = int(0.3 * len(up)), int(0.5 * len(up))
    fp, cp = set(up[:a]), set(up[a:b])
    fi = np.array([p in fp for p in pid]); ci = np.array([p in cp for p in pid]); ti = ~(fi | ci)
    sm = S[fi].mean()
    bb = float(((S[fi] - sm) * (y[fi] - y[fi].mean())).sum() / ((S[fi] - sm) ** 2).sum())
    aff = lambda q: y[fi].mean() + bb * (np.asarray(q, float) - sm)
    base = float(y[fi].mean())
    pc, yc, pidc = aff(S[ci]), y[ci], pid[ci]
    pt, yt, pidt = aff(S[ti]), y[ti], pid[ti]
    giso = ap.iso_fit(pc, yc); gtl = ap.taillin(pc, yc)
    out = []

    # prompt-conditional maps, fitted on the calibration prompts
    Zc, sbarc = prompt_features(pc, pidc, giso)
    Zt, sbart = prompt_features(pt, pidt, giso)
    pcr = _ridge(Zc, yc)
    dev_c, dev_t = pc - sbarc, pt - sbart
    hb_c = ap.iso_fit(sbarc, yc)
    r_c = yc - hb_c(sbarc)
    h_iso = ap.iso_fit(dev_c, r_c); h_tl = ap.taillin(dev_c, r_c)
    orc = _ridge(Zt, yt)
    fc = {'raw': pt, 'iso': giso(pt), 'tl': np.asarray(gtl(pt), float),
          'pcr': pcr(Zt), 'pciso': hb_c(sbart) + h_iso(dev_t),
          'pctl': hb_c(sbart) + np.asarray(h_tl(dev_t), float), 'orc': orc(Zt)}
    fc = {k: np.where(np.isfinite(v), v, pt) for k, v in fc.items()}
    rho = float(spearmanr(pt, yt).statistic)
    rho_w = np.nan
    d = pd.DataFrame(dict(p=pidt, s=pt, y=yt, i=np.arange(len(yt))))
    big = d[d.groupby('p').p.transform('size') >= 2]
    if len(big) >= 100:
        ws = big.groupby('p').apply(lambda q: spearmanr(q.s, q.y).statistic if q.s.std() > 0 else np.nan)
        rho_w = float(np.nanmedian(ws.values))

    def add(policy, n, chosen, ceiling, extra=None):
        if not np.isfinite(ceiling) or ceiling < 1e-9 or len(chosen) < 10:
            return
        row = dict(attr=attr, seed=seed, policy=policy, n=n, rho=rho, rho_within=rho_w,
                   npick=len(chosen), cap=float(yt[chosen].mean() - base) / ceiling)
        for k in METHODS:
            row[k] = float(fc[k][chosen].mean() - yt[chosen].mean()) / ceiling
        if extra:
            row.update(extra)
        out.append(row)

    # native best-of-n within a prompt
    if len(big) >= 100:
        ch = big.loc[big.groupby('p').s.idxmax()].i.values
        add('within', int(round(big.groupby('p').size().mean())), ch,
            float(big.groupby('p').y.max().mean() - base))
        # the same prompts, a random response each: selection removed
        rnd = big.groupby('p').apply(lambda q: q.i.values[rng.randint(len(q))]).values
        add('within_rand', 0, rnd, float(big.groupby('p').y.max().mean() - base))
    # within-prompt at fixed n, by subsampling responses of prompts that have enough
    for n in NS:
        sub = d[d.groupby('p').p.transform('size') >= n]
        if sub.p.nunique() < 30:
            continue
        idx = sub.groupby('p').apply(lambda q: q.i.values[rng.choice(len(q), n, replace=False)])
        M = np.stack(idx.values)
        ch = M[np.arange(len(M)), np.argmax(pt[M], axis=1)]
        add('within_n', n, ch, float(yt[M].max(axis=1).mean() - base))
    # pooled best-of-n across prompts, for contrast
    for n in NS:
        o = rng.permutation(len(yt)); gg = len(o) // n
        if gg < 10:
            continue
        M = o[:gg * n].reshape(gg, n)
        ch = M[np.arange(gg), np.argmax(pt[M], axis=1)]
        add('pool', n, ch, float(yt[M].max(axis=1).mean() - base))
    return out


def report(df, name, tag, L):
    def emit(s):
        L.append(s); print(s, flush=True)
    g = lambda v: int(round(1000 * float(v)))
    pc = lambda b: int(round(100 * float(np.mean(b))))
    for attr in ATTR:
        m = df[(df.attr == attr)]
        if not len(m):
            continue
        for pol, n in [('within', None), ('within_rand', None)] + [('within_n', k) for k in NS] + \
                      [('pool', k) for k in NS]:
            s = m[m.policy == pol] if n is None else m[(m.policy == pol) & (m.n == n)]
            if not len(s):
                continue
            s = s.groupby('seed').median(numeric_only=True)
            emit('AU %s %s %s %s%s rho %d rhow %d cap %d | %s | best %s' % (
                name, tag, attr, pol, '' if n is None else ' n%d' % n,
                g(s.rho.median()), g(s.rho_within.median()), g(s.cap.median()),
                ' | '.join('%s %d %d' % (k, g(s[k].median()), pc(s[k].abs() < s.raw.abs()))
                           for k in METHODS),
                min(METHODS, key=lambda k: abs(float(s[k].median())))))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'run'
    ap.DATA = DATA
    if cmd == 'report':
        report(pd.read_csv(OUT), 'all', TAG, [])
        print('PROBE_AU_DONE', flush=True); sys.exit(0)
    L = []; rows = []
    for name in ap.SETS:
        df = ap.load(name)
        print('%s rows %d prompts %d' % (name, len(df), df.pid.nunique()), flush=True)
        S = score_pairs(name, df)
        if cmd == 'score':
            continue
        r = []
        for attr in ATTR:
            for seed in range(SEEDS):
                r.extend(one_seed(S, df, attr, seed))
        r = pd.DataFrame(r); r['dataset'] = name; r['model'] = TAG
        rows.append(r)
        report(r, name, TAG, L)
    if cmd != 'score':
        pd.concat(rows).to_csv(OUT, index=False)
        print('AUMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8], flush=True)
    print('PROBE_AU_DONE', flush=True)
