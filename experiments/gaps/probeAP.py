"""Probe AP -- the gap for a pretrained reward model, with best-of-n at larger n.

Reward model: a published reward model (default Skywork-Reward-V2-Qwen3-0.6B; set
PROBEAP_LM for the 1.7B model), scored once on every prompt and response.  Two scores
are studied:
  rm    the reward model's own scalar, placed on the rating scale by a least-squares
        affine map fitted on the fit slice (the affinely calibrated score of the theory)
  rmh   a ridge head on the reward model's final hidden state and scalar, trained on
        the fit slice (a fine-tuned head on the reward backbone)
Prompts are split 30% fit, 20% calibration, 50% candidates, over 20 seeds.
Policies, all optimizing the score:
  topk   the K best of all candidates
  bestn  the best response per prompt (native n of the dataset)
  pool   candidates are partitioned at random into groups of n = 2..64 and the best of
         each group is kept (best-of-n at larger n; ratings are on one absolute scale)
For each: gap of the predicted over the human-rated gain, divided by the achievable
gain, for the score itself (raw), isotonic (iso) and isotonic with a linear tail (tl).
"""
import os, sys, json, gzip, hashlib, warnings, urllib.request
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

SETS = {'helpsteer': 'https://huggingface.co/datasets/nvidia/HelpSteer/resolve/main/train.jsonl.gz',
        'helpsteer2': 'https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/main/train.jsonl.gz'}
ATTR = ('helpfulness', 'correctness')
LM = os.environ.get('PROBEAP_LM', 'Skywork/Skywork-Reward-V2-Qwen3-0.6B')
TAG = LM.split('/')[-1]
DATA = os.environ.get('PROBEAP_DATA', 'rewardlm')
NCAP = int(os.environ.get('PROBEAP_NCAP', '4000'))
SEEDS, KS, NS = 20, (10, 20, 50, 128), (2, 4, 8, 16, 32, 64)


def load(name):
    os.makedirs(DATA, exist_ok=True)
    fn = os.path.join(DATA, name + '.jsonl.gz')
    if not os.path.exists(fn):
        urllib.request.urlretrieve(SETS[name], fn + '.tmp'); os.replace(fn + '.tmp', fn)
    rows = [json.loads(l) for l in gzip.open(fn, 'rt', encoding='utf-8')]
    df = pd.DataFrame(rows)[['prompt', 'response'] + list(ATTR)].dropna().reset_index(drop=True)
    df['pid'] = pd.factorize(df.prompt)[0]
    pids = np.random.RandomState(0).permutation(df.pid.nunique())
    cnt = df.pid.value_counts(); keep, tot = [], 0
    for p in pids:
        keep.append(p); tot += int(cnt[p])
        if tot >= NCAP:
            break
    return df[df.pid.isin(set(keep))].reset_index(drop=True)


def score(name, df):
    fs = os.path.join(DATA, '%s_%s_%d_s.npy' % (name, TAG, len(df)))
    fh = os.path.join(DATA, '%s_%s_%d_h.npy' % (name, TAG, len(df)))
    if os.path.exists(fs) and os.path.exists(fh):
        return np.load(fs), np.load(fh)
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(int(os.environ.get('PROBEAP_THREADS', '64')))
    tok = AutoTokenizer.from_pretrained(LM)
    model = AutoModelForSequenceClassification.from_pretrained(LM, num_labels=1, torch_dtype=torch.float32)
    model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.config.pad_token_id = tok.pad_token_id
    tok.padding_side = 'left'
    texts = []
    for p, r in zip(df.prompt.values, df.response.values):
        pi = tok(str(p), add_special_tokens=False)['input_ids'][-160:]
        ri = tok(str(r), add_special_tokens=False)['input_ids'][:256]
        conv = [{'role': 'user', 'content': tok.decode(pi)}, {'role': 'assistant', 'content': tok.decode(ri)}]
        texts.append(tok.apply_chat_template(conv, tokenize=False))
    order = np.argsort([len(t) for t in texts]); S = np.zeros(len(texts), dtype=np.float32); H = None; bs = 16
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            ix = order[i:i + bs]
            enc = tok([texts[j] for j in ix], return_tensors='pt', padding=True, truncation=True,
                      max_length=520, add_special_tokens=False)
            o = model(**enc, output_hidden_states=True)
            S[ix] = o.logits[:, 0].float().numpy()
            h = o.hidden_states[-1][:, -1, :].float().numpy()
            if H is None:
                H = np.zeros((len(texts), h.shape[1]), dtype=np.float32)
            H[ix] = h
            if (i // bs) % 25 == 0:
                print('  score %s %s %d/%d' % (name, TAG, i, len(texts)), flush=True)
    np.save(fs, S); np.save(fh, H)
    return S, H


def iso_fit(x, y):
    from sklearn.isotonic import IsotonicRegression
    ir = IsotonicRegression(out_of_bounds='clip').fit(np.asarray(x, float), np.asarray(y, float))
    return lambda v: ir.predict(np.asarray(v, float))


def taillin(x, y):
    g = iso_fit(x, y); thr = np.quantile(x, 0.8); m = x >= thr
    if m.sum() < 8 or np.ptp(x[m]) < 1e-12:
        return g
    xm, ym = x[m].mean(), y[m].mean()
    b = float(((x[m] - xm) * (y[m] - ym)).sum() / ((x[m] - xm) ** 2).sum())
    return lambda v: np.where(np.asarray(v, float) >= thr, ym + b * (np.asarray(v, float) - xm), g(v))


def ridge_head(Zf, yf):
    ym = yf.mean(); n = len(yf); cut = int(0.8 * n); best = None
    Gm = Zf[:cut].T @ Zf[:cut]; b = Zf[:cut].T @ (yf[:cut] - ym)
    for lam in (10.0, 100.0, 1000.0, 10000.0, 100000.0):
        w = np.linalg.solve(Gm + lam * np.eye(Zf.shape[1]), b)
        e = float(((Zf[cut:] @ w + ym - yf[cut:]) ** 2).mean())
        if best is None or e < best[0]:
            best = (e, lam)
    w = np.linalg.solve(Zf.T @ Zf + best[1] * np.eye(Zf.shape[1]), Zf.T @ (yf - ym))
    return lambda Z: Z @ w + ym


def one_seed(S, H, df, attr, seed):
    from scipy.stats import spearmanr
    y = df[attr].values.astype(float); pid = df.pid.values
    rng = np.random.RandomState(1000 * seed + 17)
    up = rng.permutation(np.unique(pid)); a, b = int(0.3 * len(up)), int(0.5 * len(up))
    fp, cp = set(up[:a]), set(up[a:b])
    fi = np.array([p in fp for p in pid]); ci = np.array([p in cp for p in pid]); ti = ~(fi | ci)
    base = float(y[fi].mean()); yt = y[ti]; pt_id = pid[ti]; out = []
    sm, ssd = S[fi].mean(), S[fi].std() + 1e-9
    bb = float(((S[fi] - sm) * (y[fi] - y[fi].mean())).sum() / ((S[fi] - sm) ** 2).sum())
    rm = lambda s: y[fi].mean() + bb * (s - sm)
    mu, sd = H[fi].mean(0), H[fi].std(0) + 1e-8
    Z = np.c_[(H - mu) / sd, (S - sm) / ssd]
    head = ridge_head(Z[fi], y[fi])
    for tag, pc, pt in (('rm', rm(S[ci]), rm(S[ti])), ('rmh', head(Z[ci]), head(Z[ti]))):
        rec = {'raw': pt, 'iso': iso_fit(pc, y[ci])(pt), 'tl': np.asarray(taillin(pc, y[ci])(pt), float)}
        rho = float(spearmanr(pt, yt).statistic)
        def add(policy, n, chosen, ceiling):
            if ceiling < 1e-9:
                return
            row = dict(attr=attr, seed=seed, score=tag, policy=policy, n=n, rho=rho,
                       cap=float(yt[chosen].mean() - base) / ceiling)
            for k in rec:
                row[k] = float(rec[k][chosen].mean() - yt[chosen].mean()) / ceiling
            out.append(row)
        for K in KS:
            add('topk', K, np.argsort(-pt)[:K], float(np.sort(yt)[-K:].mean() - base))
        d = pd.DataFrame(dict(p=pt_id, s=pt, y=yt, i=np.arange(len(yt))))
        d = d[d.groupby('p').p.transform('size') >= 2]
        if len(d) >= 100:
            add('bestn', 0, d.loc[d.groupby('p').s.idxmax()].i.values, float(d.groupby('p').y.max().mean() - base))
        for n in NS:
            o = rng.permutation(len(yt)); g = len(o) // n
            if g < 10:
                continue
            idx = o[:g * n].reshape(g, n)
            ch = idx[np.arange(g), np.argmax(pt[idx], axis=1)]
            add('pool', n, ch, float(yt[idx].max(axis=1).mean() - base))
    return out


def report(df, name, L):
    def emit(s):
        L.append(s); print(s, flush=True)
    g = lambda v: int(round(1000 * float(v)))
    for attr in ATTR:
        for tag in ('rm', 'rmh'):
            m = df[(df.attr == attr) & (df.score == tag)]
            if not len(m):
                continue
            def q3(s, c):
                return g(s[c].median()), g(s[c].quantile(.25)), g(s[c].quantile(.75))
            for pol in ('topk', 'bestn'):
                s = m[m.policy == pol].groupby('seed').median(numeric_only=True)
                if not len(s):
                    continue
                emit('AP %s %s %s %s rho %d cap %d | raw %d %d %d | iso %d %d %d | tl %d %d %d | over %d | isowin %d tlwin %d' % (
                    (name, attr, tag, pol, g(s.rho.median()), g(s.cap.median())) + q3(s, 'raw') + q3(s, 'iso') + q3(s, 'tl')
                    + (round(100 * float((s.raw > 0).mean())), round(100 * float((s.iso.abs() < s.raw.abs()).mean())),
                       round(100 * float((s.tl.abs() < s.raw.abs()).mean())))))
            p = m[m.policy == 'pool']
            parts = []
            for n in NS:
                s = p[p.n == n].set_index('seed')
                if not len(s):
                    continue
                parts.append('%d: %d %d %d %d %d' % (n, g(s.raw.median()), g(s.raw.quantile(.25)), g(s.raw.quantile(.75)),
                                                    g(s.tl.median()), round(100 * float((s.raw > 0).mean()))))
            emit('APpool %s %s %s | %s' % (name, attr, tag, ' | '.join(parts)))


if __name__ == '__main__':
    L = []
    for name in SETS:
        df = load(name)
        print('%s rows %d prompts %d' % (name, len(df), df.pid.nunique()), flush=True)
        S, H = score(name, df)
        rows = []
        for attr in ATTR:
            for seed in range(SEEDS):
                rows.extend(one_seed(S, H, df, attr, seed))
        r = pd.DataFrame(rows); r.to_csv('probeAP_%s_%s.csv' % (name, TAG), index=False)
        report(r, name, L)
    print('APMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8], flush=True)
    print('PROBE_AP_DONE', flush=True)
