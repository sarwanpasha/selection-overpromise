"""Probe AK -- the gap on Design-Bench, with model-based optimization surrogates.

Tasks (static design/score pairs from the public Design-Bench data): TF-Bind-8,
Superconductor, Ant morphology, D'Kitty morphology, UTR.  No oracle is needed: the gap
is measured exactly as on the protein assays, by holding out designs whose scores are
known.

Splits
  rand   half for training (last 30% of it the calibration slice), batch from the rest
  low    the Design-Bench setting: train on the lowest 60% of scores and select among
         the top 40%, so every candidate is better than every training design
Surrogates
  ridge  ridge regression on standardized or one-hot features
  gpw    Gaussian process with a warped output: normal-score warp of the response, a
         Bayesian linear model on 1024 random Fourier features, and the posterior mean
         mapped back through the warp by Gauss-Hermite quadrature
  ens    deep ensemble of 5 multilayer perceptrons
  coms   conservative objective model: a network trained with a penalty on its value
         at designs found by gradient ascent on itself (fixed penalty weight)
For each: reported gap, gap after isotonic and after isotonic joined to a linear tail,
and under the low split the guarded pilot rule with 20 pilot designs.
"""
import os, sys, json, glob, hashlib, warnings, urllib.request
import numpy as np
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HF   = 'https://huggingface.co/datasets/beckhamc/design_bench_data/resolve/main/'
TASKS = {'tfbind8': ('tf_bind_8-SIX6_REF_R1', 'tf_bind_8', 4),
         'superconductor': ('superconductor', 'superconductor', 0),
         'ant': ('ant_morphology', 'ant_morphology', 0),
         'dkitty': ('dkitty_morphology', 'dkitty_morphology', 0),
         'utr': ('utr', 'utr', 4)}
DATA    = os.environ.get('PROBEAK_DATA', 'designbench')
OUT     = os.environ.get('PROBEAK_OUT', 'probeAK.csv')
WORKERS = int(os.environ.get('PROBEAK_WORKERS', '8'))
NCAP, SEEDS, KS, CALIB, PILOT = 20000, 10, (10, 20, 50, 128), 0.30, 20
SURR = tuple(os.environ.get('PROBEAK_SURR', 'ridge,gpw,ens,coms,roma').split(','))


def download():
    os.makedirs(DATA, exist_ok=True)
    for t, (folder, prefix, _) in TASKS.items():
        for i in range(40):
            got = True
            for part in ('x', 'y'):
                fn = '%s-%s-%d.npy' % (prefix, part, i)
                dst = os.path.join(DATA, fn)
                if os.path.exists(dst) and os.path.getsize(dst) > 0:
                    continue
                try:
                    urllib.request.urlretrieve(HF + folder + '/' + fn, dst + '.tmp')
                    os.replace(dst + '.tmp', dst)
                except Exception as e:
                    got = False
                    if os.path.exists(dst + '.tmp'):
                        os.remove(dst + '.tmp')
                    break
            if not got:
                break
        n = len(glob.glob(os.path.join(DATA, prefix + '-x-*.npy')))
        print('download %s shards %d' % (t, n), flush=True)


def load(task):
    folder, prefix, ntok = TASKS[task]
    xs, ys = [], []
    for i in range(40):
        fx = os.path.join(DATA, '%s-x-%d.npy' % (prefix, i)); fy = os.path.join(DATA, '%s-y-%d.npy' % (prefix, i))
        if not (os.path.exists(fx) and os.path.exists(fy)):
            break
        xs.append(np.load(fx, allow_pickle=False)); ys.append(np.load(fy, allow_pickle=False))
    X = np.concatenate(xs); y = np.concatenate(ys).reshape(-1).astype(float)
    if ntok:
        X = X.reshape(len(X), -1).astype(int)
        oh = np.zeros((X.shape[0], X.shape[1] * ntok), dtype=np.float32)
        for j in range(X.shape[1]):
            oh[np.arange(len(X)), j * ntok + np.clip(X[:, j], 0, ntok - 1)] = 1.0
        X = oh
    else:
        X = X.reshape(len(X), -1).astype(np.float64)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    X, y = X[ok], y[ok]
    if len(y) > NCAP:
        sel = np.random.RandomState(0).choice(len(y), NCAP, replace=False)
        X, y = X[sel], y[sel]
    return X, y


def iso_fit(x, y):
    from sklearn.isotonic import IsotonicRegression
    ir = IsotonicRegression(out_of_bounds='clip').fit(np.asarray(x, float), np.asarray(y, float))
    return lambda v: ir.predict(np.asarray(v, float))


def ridge_fit(Xf, yf):
    ym = yf.mean(); n = len(yf); cut = int(0.8 * n); best = None
    G = Xf[:cut].T @ Xf[:cut]; b = Xf[:cut].T @ (yf[:cut] - ym)
    for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0):
        w = np.linalg.solve(G + lam * np.eye(Xf.shape[1]), b)
        e = float(((Xf[cut:] @ w + ym - yf[cut:]) ** 2).mean())
        if best is None or e < best[0]:
            best = (e, lam)
    w = np.linalg.solve(Xf.T @ Xf + best[1] * np.eye(Xf.shape[1]), Xf.T @ (yf - ym))
    return lambda Z: Z @ w + ym


def gpw_fit(Xf, yf, rng, D=1024):
    from scipy.stats import norm
    n = len(yf)
    order = np.argsort(yf); ranks = np.empty(n); ranks[order] = np.arange(1, n + 1)
    yw = norm.ppf(ranks / (n + 1.0))
    ys_sorted, yw_sorted = yf[order], yw[order]
    sub = Xf[rng.choice(n, min(300, n), replace=False)]
    d2 = ((sub[:, None, :] - sub[None, :, :]) ** 2).sum(-1)
    med = float(np.median(d2[d2 > 0])) if (d2 > 0).any() else 1.0
    W = rng.normal(size=(Xf.shape[1], D)) * np.sqrt(1.0 / med)
    b = rng.uniform(0, 2 * np.pi, D)
    Z = lambda X: np.sqrt(2.0 / D) * np.cos(X @ W + b)
    Zf = Z(Xf); cut = int(0.8 * n); best = None
    for lam in (1e-3, 1e-2, 1e-1, 1.0):
        w = np.linalg.solve(Zf[:cut].T @ Zf[:cut] + lam * np.eye(D), Zf[:cut].T @ yw[:cut])
        e = float(((Zf[cut:] @ w - yw[cut:]) ** 2).mean())
        if best is None or e < best[0]:
            best = (e, lam)
    lam = best[1]; s2 = max(best[0], 1e-6)
    A_inv = np.linalg.inv(Zf.T @ Zf + lam * np.eye(D))
    w = A_inv @ Zf.T @ yw
    nodes, wts = np.polynomial.hermite_e.hermegauss(15); wts = wts / wts.sum()
    def pred(X):
        Zq = Z(X); mu = Zq @ w
        var = s2 * (1.0 + np.einsum('ij,jk,ik->i', Zq, A_inv, Zq))
        sd = np.sqrt(np.maximum(var, 1e-12))
        out = np.zeros(len(mu))
        for t, wt in zip(nodes, wts):
            out += wt * np.interp(mu + sd * t, yw_sorted, ys_sorted)
        return out
    return pred


def ens_fit(Xf, yf, seed):
    from sklearn.neural_network import MLPRegressor
    mu, sd = yf.mean(), yf.std() + 1e-12
    ms = []
    for j in range(5):
        m = MLPRegressor(hidden_layer_sizes=(128, 128), alpha=1e-4, early_stopping=True,
                         validation_fraction=0.15, n_iter_no_change=10, max_iter=150,
                         random_state=100 * seed + j)
        m.fit(Xf, (yf - mu) / sd); ms.append(m)
    return lambda X: mu + sd * np.mean([m.predict(X) for m in ms], axis=0)


def coms_fit(Xf, yf, seed, alpha=0.5, steps=10, eta=0.05, epochs=30):
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed)
    mu, sd = float(yf.mean()), float(yf.std() + 1e-12)
    X = torch.tensor(Xf, dtype=torch.float32); Y = torch.tensor((yf - mu) / sd, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    n = len(Y)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]; xb, yb = X[idx], Y[idx]
            xa = xb.clone().detach()
            for _ in range(steps):
                xa.requires_grad_(True)
                g, = torch.autograd.grad(net(xa).sum(), xa)
                xa = (xa + eta * g).detach()
            fb = net(xb).squeeze(-1)
            loss = ((fb - yb) ** 2).mean() + alpha * (net(xa).mean() - fb.mean())
            opt.zero_grad(); loss.backward(); opt.step()
    def pred(Z):
        with torch.no_grad():
            return mu + sd * net(torch.tensor(np.asarray(Z), dtype=torch.float32)).squeeze(-1).numpy()
    return pred


def roma_fit(Xf, yf, seed, eps=0.1, alpha=1.0, epochs=30, adapt_steps=5, prox=10.0):
    """Reimplementation of the two stages of RoMA (Yu et al., 2021).  Stage 1 trains the
    network with a local smoothness penalty: the squared change of the output under the
    worst input perturbation of norm eps, found by one normalized gradient step.  Stage 2
    adapts the weights at the queried designs: a few steps that reduce the same
    smoothness penalty at the best-scoring queried designs while a proximity term keeps
    the predictions on training data at their pretrained values."""
    import torch, copy
    torch.set_num_threads(1); torch.manual_seed(seed)
    mu, sd = float(yf.mean()), float(yf.std() + 1e-12)
    X = torch.tensor(Xf, dtype=torch.float32); Y = torch.tensor((yf - mu) / sd, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 256), torch.nn.ReLU(),
                              torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 1))
    def smooth(model, xb):
        xa = xb.clone().detach().requires_grad_(True)
        g, = torch.autograd.grad(model(xa).sum(), xa)
        delta = eps * g / (g.norm(dim=1, keepdim=True) + 1e-8)
        return ((model(xb + delta.detach()) - model(xb)) ** 2).mean()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3); n = len(Y)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]; xb, yb = X[idx], Y[idx]
            loss = ((net(xb).squeeze(-1) - yb) ** 2).mean() + alpha * smooth(net, xb)
            opt.zero_grad(); loss.backward(); opt.step()
    ref = X[torch.randperm(n)[:512]]
    with torch.no_grad():
        ref_out = net(ref).detach()
    def pred(Z):
        Zt = torch.tensor(np.asarray(Z), dtype=torch.float32)
        m = copy.deepcopy(net)
        with torch.no_grad():
            top = torch.argsort(-m(Zt).squeeze(-1))[:256]
        o2 = torch.optim.Adam(m.parameters(), lr=1e-4)
        for _ in range(adapt_steps):
            loss = smooth(m, Zt[top]) + prox * ((m(ref) - ref_out) ** 2).mean()
            o2.zero_grad(); loss.backward(); o2.step()
        with torch.no_grad():
            return mu + sd * m(Zt).squeeze(-1).numpy()
    return pred


def taillin(x, y):
    g = iso_fit(x, y); thr = np.quantile(x, 0.8); m = x >= thr
    if m.sum() < 8 or np.ptp(x[m]) < 1e-12:
        return g
    xm, ym = x[m].mean(), y[m].mean()
    b = float(((x[m] - xm) * (y[m] - ym)).sum() / ((x[m] - xm) ** 2).sum())
    return lambda v: np.where(np.asarray(v, float) >= thr, ym + b * (np.asarray(v, float) - xm), g(v))


def run_job(job):
    task, split, seed = job
    try:
        return _run_job(task, split, seed)
    except Exception as e:
        print('FAILED', task, split, seed, type(e).__name__, e, flush=True)
        return []


def _run_job(task, split, seed):
    from scipy.stats import spearmanr
    import probeAQ
    X, y = load(task)
    n = len(y)
    rng = np.random.RandomState(1000 * seed + 11)
    if split == 'rand':
        o = rng.permutation(n); cut = n // 2
        tr, te = o[:cut], o[cut:]
    else:
        o = np.argsort(y); cut = int(0.6 * n)
        tr, te = o[:cut].copy(), o[cut:].copy(); rng.shuffle(tr); rng.shuffle(te)
    ncal = int(round(CALIB * len(tr)))
    fit_i, cal_i = tr[:-ncal], tr[-ncal:]
    mu, sd = X[fit_i].mean(0), X[fit_i].std(0) + 1e-9
    S = lambda A: (A - mu) / sd
    Xf, Xc, Xt = S(X[fit_i]), S(X[cal_i]), S(X[te])
    yf, yc, yt = y[fit_i], y[cal_i], y[te]
    base = float(np.median(yf))
    q = np.quantile(y, [0.5, 0.75, 0.99]); tau = float((q[2] - q[0]) / max(q[1] - q[0], 1e-12) / 3.449049)
    out = []
    for k in SURR:
        try:
            fn = {'ridge': lambda: ridge_fit(Xf, yf), 'gpw': lambda: gpw_fit(Xf, yf, np.random.RandomState(seed)),
                  'ens': lambda: ens_fit(Xf, yf, seed), 'coms': lambda: coms_fit(Xf, yf, seed),
                  'roma': lambda: roma_fit(Xf, yf, seed)}[k]()
            pc = np.asarray(fn(Xc), float); pt = np.asarray(fn(Xt), float)
            if not (np.isfinite(pc).all() and np.isfinite(pt).all()):
                raise ValueError('nonfinite')
        except Exception as e:
            print('  fit-fail', task, split, seed, k, type(e).__name__, e, flush=True)
            continue
        rho = spearmanr(pt, yt).statistic
        iso_t = iso_fit(pc, yc)(pt)
        tl_t = np.asarray(taillin(pc, yc)(pt), float)
        perm = np.random.RandomState(7919 * seed + 3).permutation(len(yt))
        pil, ev = perm[:PILOT], perm[PILOT:]
        try:
            fc = probeAQ.forecasts2(iso_fit, pc, yc, pt[pil], yt[pil], pt[ev], yt[ev],
                                    np.random.RandomState(31 * seed))
            guard = fc
        except Exception as e:
            guard = None
        for K in KS:
            top = np.argsort(-pt)[:K]
            ceiling = float(np.sort(yt)[-K:].mean() - base)
            if abs(ceiling) < 1e-9:
                continue
            real = float(yt[top].mean() - base)
            row = dict(task=task, split=split, seed=seed, surr=k, K=K, n=int(n), tau=tau,
                       rho=float(rho) if np.isfinite(rho) else None, ceiling=ceiling, realized=real,
                       captured=real / ceiling, raw=float(pt[top].mean() - base),
                       iso=float(iso_t[top].mean() - base), taillin=float(tl_t[top].mean() - base))
            if guard is not None:
                pe, ye = pt[ev], yt[ev]; t2 = np.argsort(-pe)[:K]
                c2 = float(np.sort(ye)[-K:].mean() - base)
                row.update(p_ceiling=c2, p_realized=float(ye[t2].mean() - base),
                           p_raw=float(pe[t2].mean() - base), p_giso=float(guard['giso'][t2].mean() - base),
                           p_gtl=float(guard['gtl'][t2].mean() - base), p_tl=float(guard['tl'][t2].mean() - base),
                           p_iso=float(guard['iso'][t2].mean() - base))
            out.append(row)
    return out


def report(df):
    lines = []
    def emit(s):
        lines.append(s); print(s, flush=True)
    def q3(v):
        v = np.asarray(v, float); v = v[np.isfinite(v)]
        if not len(v):
            return (-9999, -9999, -9999)
        return tuple(int(round(1000 * x)) for x in np.percentile(v, [50, 25, 75]))
    pc = lambda b: int(round(100 * float(np.mean(b))))
    d = df.copy()
    for c in ('raw', 'iso', 'taillin'):
        d['g_' + c] = (d[c] - d.realized) / d.ceiling
    for c in ('raw', 'giso', 'gtl', 'tl', 'iso'):
        d['gp_' + c] = (d['p_' + c] - d.p_realized) / d.p_ceiling
    for task in TASKS:
        for split in ('rand', 'low'):
            for k in SURR:
                m = d[(d.task == task) & (d.split == split) & (d.surr == k)]
                if not len(m):
                    continue
                a = m.groupby('seed', as_index=False).median(numeric_only=True)
                emit('AK2 %s %s %s rho %d cap %d | raw %d %d %d | iso %d %d %d | tl %d %d %d | over %d | isowin %d tlwin %d' % (
                    (task, split, k, q3(a.rho)[0], q3(a.captured)[0]) + q3(a.g_raw) + q3(a.g_iso) + q3(a.g_taillin)
                    + (pc(a.g_raw > 0), pc(a.g_iso.abs() < a.g_raw.abs()), pc(a.g_taillin.abs() < a.g_raw.abs()))))
                emit('AK2p %s %s %s | praw %d %d %d | giso %d %d %d | gtl %d %d %d | gisowin %d gtlwin %d' % (
                    (task, split, k) + q3(a.gp_raw) + q3(a.gp_giso) + q3(a.gp_gtl)
                    + (pc(a.gp_giso.abs() < a.gp_raw.abs()), pc(a.gp_gtl.abs() < a.gp_raw.abs()))))
    print('AKMD5 ' + hashlib.md5('\n'.join(lines).encode()).hexdigest()[:8], flush=True)


if __name__ == '__main__':
    import pandas as pd
    from multiprocessing import Pool
    if len(sys.argv) > 1 and sys.argv[1] == 'report':
        report(pd.read_csv(OUT)); print('PROBE_AK_DONE', flush=True); sys.exit(0)
    download()
    jobs = []
    for t in (os.environ.get('PROBEAK_TASKS', '').split(',') if os.environ.get('PROBEAK_TASKS') else TASKS):
        try:
            X, y = load(t); print('loaded', t, X.shape, round(float(y.mean()), 3), flush=True)
        except Exception as e:
            print('LOAD FAIL', t, type(e).__name__, e, flush=True); continue
        for sp in ('rand', 'low'):
            for s in range(SEEDS):
                jobs.append((t, sp, s))
    JL = os.path.splitext(OUT)[0] + '_rows.jsonl'
    done = set()
    if os.path.exists(JL):
        for line in open(JL):
            try:
                r = json.loads(line); done.add((r['task'], r['split'], r['seed']))
            except Exception: pass
    todo = [j for j in jobs if j not in done]
    print('probeAK jobs %d todo %d workers %d' % (len(jobs), len(todo), WORKERS), flush=True)
    with Pool(WORKERS) as pool, open(JL, 'a') as fh:
        for i, rows in enumerate(pool.imap_unordered(run_job, todo), 1):
            for r in rows: fh.write(json.dumps(r) + '\n')
            fh.flush()
            if i % 10 == 0 or i == len(todo):
                print('  probeAK %d/%d' % (i, len(todo)), flush=True)
    df = pd.DataFrame([json.loads(l) for l in open(JL)])
    df.to_csv(OUT, index=False)
    print('=== PROBE AK ===', flush=True)
    try:
        report(df)
    except Exception as e:
        import traceback; traceback.print_exc()
        print('REPORT FAIL', type(e).__name__, e, flush=True)
    print('PROBE_AK_DONE', flush=True)
