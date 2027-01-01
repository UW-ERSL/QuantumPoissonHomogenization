"""Table 2 (Section 3.4): candidate permutations P in the oracle r <- P(r ^ T(d) ^ C_l), p = 1/4.
For each P: mean and standard deviation of k_eff/k_max over 1000 uniform random 32-bit seeds,
L = 3 (64 x 64), rho = 1e4, c = 1 and c = 2, against independent random choices (iid reference,
same solver, 1000 draws). z = (mean - iid mean) / combined standard error; |z| <= 3 counts as a match."""
import sys, os; os.environ['OMP_NUM_THREADS'] = '1'


import numpy as np; from multiprocessing import Pool
from solver import keff
import harness
from harness import iid
S = 1000
V = [("feistel", dict(w=32, R=10)), ("feistel", dict(w=32, R=6)),
     ("feistel_mix", dict(R=4, inject='spread', ands_per_round=4)),
     ("feistel_mix", dict(R=4, inject='spread', ands_per_round=8))]
def iid_job(a):
    c, k = a; h = iid(64, 3, 0.25, k, c); kk = keff(np.where(h, 1e-4, 1.0)); return c, (kk[0, 0] + kk[1, 1]) / 2
def stats(k): return k.mean(), k.std(), k.std() / np.sqrt(len(k))
if __name__ == '__main__':
    with Pool(4) as pool: R = pool.map(iid_job, [(c, k) for c in (1, 2) for k in range(S)])
    ref = {c: stats(np.array([r[1] for r in R if r[0] == c])) for c in (1, 2)}
    print('%-50s | ' % 'independent choices' + ' | '.join('c=%d mean %.4f std %.4f' % (c, ref[c][0], ref[c][1]) for c in (1, 2)), flush=True)
    import perms
    seeds = np.random.default_rng(31337).integers(0, 1 << 32, S, dtype=np.uint64)
    for f, kw in V:
        tof = getattr(perms, f)(**kw)[2]
        with Pool(4, initializer=harness._init, initargs=((f, kw),)) as pool:
            R = pool.map(harness._job, [(c, int(s)) for c in (1, 2) for s in seeds])
        out = []
        for c in (1, 2):
            m, sd, se = stats(np.array([r[1] for r in R if r[0] == c]))
            out.append('c=%d mean %.4f (z=%+.1f) std %.4f' % (c, m, (m - ref[c][0]) / np.hypot(se, ref[c][2]), sd))
        print('%-40s ANDs=%4d | %s' % (f + str(kw), tof, ' | '.join(out)), flush=True)
