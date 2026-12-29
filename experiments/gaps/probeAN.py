"""Probe AN -- the gap for a learned reward model over language-model responses.

Data: HelpSteer and HelpSteer2 (prompt, response, human ratings from 0 to 4 for
helpfulness, correctness and coherence).  Reward model: a small pretrained language
model (frozen) whose mean-pooled last hidden state of the prompt and response feeds a
trained head, either ridge regression or a deep ensemble of 5 multilayer perceptrons.
Prompts are split, so no prompt appears on both sides: half of the prompts train the
head (the last 30% of them form the calibration slice) and the rest supply candidates.

Two selection policies, both optimizing the reward model:
  topk   the K responses with the highest predicted reward among all candidates
  bestn  for every candidate prompt with at least 2 responses, the response the reward
         model prefers (best-of-n sampling)
For each: the gap between the predicted and the human-rated gain of the selected
responses, divided by the achievable gain, before and after isotonic recalibration and
isotonic joined to a linear tail.  Values x1000 as median, 25%, 75% over seeds.
"""
import os, sys, json, gzip, hashlib, warnings, urllib.request
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore')

SETS = {'helpsteer': 'https://huggingface.co/datasets/nvidia/HelpSteer/resolve/main/train.jsonl.gz',
        'helpsteer2': 'https://huggingface.co/datasets/nvidia/HelpSteer2/resolve/main/train.jsonl.gz'}
ATTR = ('helpfulness', 'correctness', 'coherence')
LM = os.environ.get('PROBEAN_LM', 'HuggingFaceTB/SmolLM2-135M')
DATA = os.environ.get('PROBEAN_DATA', 'rewardlm')
OUT = os.environ.get('PROBEAN_OUT', 'probeAN.csv')
WORKERS = int(os.environ.get('PROBEAN_WORKERS', '8'))
NCAP, SEEDS, KS, CALIB = int(os.environ.get('PROBEAN_NCAP', '12000')), 10, (10, 20, 50, 128), 0.30
HEADS = ('ridge', 'ens')


def load(name):
    os.makedirs(DATA, exist_ok=True)
    fn = os.path.join(DATA, name + '.jsonl.gz')
    if not os.path.exists(fn):
        urllib.request.urlretrieve(SETS[name], fn + '.tmp'); os.replace(fn + '.tmp', fn)
    rows = [json.loads(l) for l in gzip.open(fn, 'rt', encoding='utf-8')]
    df = pd.DataFrame(rows)[['prompt', 'response'] + list(ATTR)].dropna().reset_index(drop=True)
    df['pid'] = pd.factorize(df.prompt)[0]
    pids = np.random.RandomState(0).permutation(df.pid.nunique())
    keep, tot = [], 0
    cnt = df.pid.value_counts()
    for p in pids:
        keep.append(p); tot += int(cnt[p])
        if tot >= NCAP:
            break
    return df[df.pid.isin(set(keep))].reset_index(drop=True)


def embed(name, df):
    fn = os.path.join(DATA, '%s_%s_%d.npy' % (name, LM.split('/')[-1], len(df)))
    if os.path.exists(fn):
        return np.load(fn)
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(int(os.environ.get('PROBEAN_THREADS', '48')))
    tok = AutoTokenizer.from_pretrained(LM); model = AutoModel.from_pretrained(LM); model.eval()
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    texts = []
    for p, r in zip(df.prompt.values, df.response.values):
        pi = tok(str(p), add_special_tokens=False)['input_ids'][-96:]
        ri = tok(str(r), add_special_tokens=False)['input_ids'][:160]
        texts.append(tok.decode(pi) + '\n\nResponse: ' + tok.decode(ri))
    order = np.argsort([len(t) for t in texts]); E = None; bs = 32
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            ix = order[i:i + bs]
            enc = tok([texts[j] for j in ix], return_tensors='pt', padding=True, truncation=True, max_length=280)
            h = model(**enc).last_hidden_state
            m = enc['attention_mask'].unsqueeze(-1).to(h.dtype)
            e = ((h * m).sum(1) / m.sum(1).clamp(min=1)).float().numpy()
            if E is None:
                E = np.zeros((len(texts), e.shape[1]), dtype=np.float32)
            E[ix] = e
            if (i // bs) % 25 == 0:
                print('  embed %s %d/%d' % (name, i, len(texts)), flush=True)
    np.save(fn, E)
    return E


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


def ridge_fit(Xf, yf):
    ym = yf.mean(); n = len(yf); cut = int(0.8 * n); best = None
    G = Xf[:cut].T @ Xf[:cut]; b = Xf[:cut].T @ (yf[:cut] - ym)
    for lam in (1.0, 10.0, 100.0, 1000.0, 10000.0):
        w = np.linalg.solve(G + lam * np.eye(Xf.shape[1]), b)
        e = float(((Xf[cut:] @ w + ym - yf[cut:]) ** 2).mean())
        if best is None or e < best[0]:
            best = (e, lam)
    w = np.linalg.solve(Xf.T @ Xf + best[1] * np.eye(Xf.shape[1]), Xf.T @ (yf - ym))
    return lambda Z: Z @ w + ym


def ens_fit(Xf, yf, seed):
    from sklearn.neural_network import MLPRegressor
    mu, sd = yf.mean(), yf.std() + 1e-12
    ms = []
    for j in range(5):
        m = MLPRegressor(hidden_layer_sizes=(128, 128), alpha=1e-3, early_stopping=True,
                         validation_fraction=0.15, n_iter_no_change=10, max_iter=150,
                         random_state=100 * seed + j)
        m.fit(Xf, (yf - mu) / sd); ms.append(m)
    return lambda X: mu + sd * np.mean([m.predict(X) for m in ms], axis=0)


G = {}
def run_job(job):
    try:
        return _run(*job)
    except Exception as e:
        print('  fail', job, type(e).__name__, e, flush=True)
        return []


def _run(name, attr, seed):
    from scipy.stats import spearmanr
    X, df = G[name]
    y = df[attr].values.astype(float); pid = df.pid.values
    rng = np.random.RandomState(1000 * seed + 13)
    up = rng.permutation(np.unique(pid)); nt = len(up) // 2
    ncal = int(round(CALIB * nt))
    fit_p, cal_p, te_p = set(up[:nt - ncal]), set(up[nt - ncal:nt]), set(up[nt:])
    fi = np.array([p in fit_p for p in pid]); ci = np.array([p in cal_p for p in pid]); ti = np.array([p in te_p for p in pid])
    mu, sd = X[fi].mean(0), X[fi].std(0) + 1e-8
    Z = (X - mu) / sd
    yt, pt_id = y[ti], pid[ti]; base = float(y[fi].mean())
    q = np.percentile(y, [50, 75, 99]); tau = float((q[2] - q[0]) / (q[1] - q[0]) / 3.449049) if q[1] - q[0] > 1e-9 else -0.001
    out = []
    for h in HEADS:
        pr = ridge_fit(Z[fi], y[fi]) if h == 'ridge' else ens_fit(Z[fi], y[fi], seed)
        pc, pt = pr(Z[ci]), pr(Z[ti])
        rec = {'raw': pt, 'iso': iso_fit(pc, y[ci])(pt), 'tail': taillin(pc, y[ci])(pt)}
        rho = float(spearmanr(pt, yt).statistic)
        for K in KS:
            top = np.argsort(-pt)[:K]
            ceiling = float(np.sort(yt)[-K:].mean() - base)
            if ceiling < 1e-9:
                continue
            row = dict(data=name, attr=attr, seed=seed, head=h, policy='topk', K=K, n=int(ti.sum()),
                       tau=tau, rho=rho, ceiling=ceiling, realized=float(yt[top].mean() - base))
            for k in rec:
                row[k] = float(rec[k][top].mean() - base)
            out.append(row)
        d = pd.DataFrame(dict(p=pt_id, s=pt, y=yt, i=np.arange(len(yt))))
        d = d[d.groupby('p').p.transform('size') >= 2]
        if len(d) >= 100:
            ch = d.loc[d.groupby('p').s.idxmax()].i.values
            ceiling = float(d.groupby('p').y.max().mean() - base)
            if ceiling > 1e-9:
                row = dict(data=name, attr=attr, seed=seed, head=h, policy='bestn', K=len(ch), n=int(len(d)),
                           tau=tau, rho=rho, ceiling=ceiling, realized=float(yt[ch].mean() - base))
                for k in rec:
                    row[k] = float(rec[k][ch].mean() - base)
                out.append(row)
    return out


def report(df):
    L = []
    def emit(s):
        L.append(s); print(s, flush=True)
    g = lambda v: int(round(1000 * float(v)))
    def q3(v):
        return g(v.median()), g(v.quantile(.25)), g(v.quantile(.75))
    d = df.copy()
    for c in ('raw', 'iso', 'tail'):
        d['g_' + c] = (d[c] - d.realized) / d.ceiling
    d['cap'] = d.realized / d.ceiling
    for name in SETS:
        for attr in ATTR:
            for h in HEADS:
                for pol in ('topk', 'bestn'):
                    m = d[(d.data == name) & (d.attr == attr) & (d['head'] == h) & (d.policy == pol)]
                    if not len(m):
                        continue
                    s = m.groupby('seed').median(numeric_only=True)
                    emit('AN %s %s %s %s n %d tau %d rho %d captured %d | raw %d %d %d | iso %d %d %d | tail %d %d %d | over %d' % (
                        (name, attr, h, pol, int(s.n.median()), g(s.tau.median()), g(s.rho.median()), g(s.cap.median()))
                        + q3(s.g_raw) + q3(s.g_iso) + q3(s.g_tail) + (round(100 * float((s.g_raw > 0).mean())),)))
    emit('ANMD5 ' + hashlib.md5('\n'.join(L).encode()).hexdigest()[:8])
    open('probeAN_report.txt', 'w').write('\n'.join(L) + '\n')


if __name__ == '__main__':
    from multiprocessing import Pool
    if len(sys.argv) > 1 and sys.argv[1] == 'report':
        report(pd.read_csv(OUT)); print('PROBE_AN_DONE', flush=True); sys.exit(0)
    for name in SETS:
        df = load(name)
        print('%s rows %d prompts %d' % (name, len(df), df.pid.nunique()), flush=True)
        G[name] = (embed(name, df), df)
    jobs = [(n, a, s) for n in SETS for a in ATTR for s in range(SEEDS)]
    print('probeAN jobs %d workers %d' % (len(jobs), WORKERS), flush=True)
    rows = []
    with Pool(WORKERS) as pool:
        for i, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            rows.extend(r)
            if i % 5 == 0 or i == len(jobs):
                print('  probeAN %d/%d' % (i, len(jobs)), flush=True)
    df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
    print('=== PROBE AN ===', flush=True)
    report(df)
    print('PROBE_AN_DONE', flush=True)
