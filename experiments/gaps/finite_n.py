"""Finite-N check of Theorem 3.3: expected shortfall with N candidates and a batch of K
against the population value at selection fraction q = K/N.

Gaussian copula with latent accuracy rho.  Fitness y = G(z); the reported score is the
affine calibration of the latent score u, as in the theorem.  The population value is
computed on 4 million draws at the threshold u > z_q; the finite value by Monte Carlo
over independent libraries of N candidates.
"""
import numpy as np, hashlib
SHAPES = {
    'saturating': lambda z: np.tanh(0.9 * z),
    'sas_0.6':    lambda z: np.sinh(0.6 * np.arcsinh(z)),
    'gaussian':   lambda z: z,
    'extended':   lambda z: np.sinh(1.7 * np.arcsinh(z)),
}
NS = (50, 100, 200, 500, 1000, 5000, 20000)
KS = (1, 5, 10, 20, 50)
RHO = 0.7
rng = np.random.RandomState(0)
lines = []
def emit(s):
    lines.append(s); print(s, flush=True)
for name, G in SHAPES.items():
    M = 4_000_000
    z = rng.normal(size=M); u = RHO * z + np.sqrt(1 - RHO ** 2) * rng.normal(size=M)
    y = G(z); sd = y.std()
    b = np.cov(y, u)[0, 1] / u.var(); a = y.mean() - b * u.mean()
    yh = a + b * u
    order = np.argsort(-u); d_sorted = (yh - y)[order]; csum = np.cumsum(d_sorted)
    def pop(q):
        k = max(1, int(round(q * M))); return csum[k - 1] / k
    for N in NS:
        reps = int(min(4000, max(200, 4e7 // N)))
        z = rng.normal(size=(reps, N)); u = RHO * z + np.sqrt(1 - RHO ** 2) * rng.normal(size=(reps, N))
        d = (a + b * u) - G(z)
        idx = np.argsort(-u, axis=1)[:, :max(KS)]
        dtop = np.take_along_axis(d, idx, axis=1)
        for K in KS:
            if K > N // 4:
                continue
            fin = dtop[:, :K].mean(1)
            se = fin.std(ddof=1) / np.sqrt(reps)
            p = pop(K / N)
            emit('FN %s N %d K %d finite %d se %d pop %d diff %d' % (
                name, N, K, round(1000 * fin.mean() / sd), round(1000 * se / sd),
                round(1000 * p / sd), round(1000 * (fin.mean() - p) / sd)))
print('FNMD5', hashlib.md5('\n'.join(lines).encode()).hexdigest()[:8])
open('finite_n_out.txt', 'w').write('\n'.join(lines) + '\n')
