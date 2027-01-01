"""Test a permutation P in the oracle s <- P(s ^ d ^ C_l), hole iff top two bits of s are 0 (p = 1/4).
Compare mean k_eff and CV with independent coins (L = 3, 64x64, rho = 1e4, 1000 uniform random seeds)."""
import sys, os; os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np; from multiprocessing import Pool
from solver import keff
U = np.uint64
IID = {1: (0.0971, 0.0017, 0.564), 2: (0.2323, 0.0011, 0.152)}
def iid(N, L, p, seed, c=1):
    rng = np.random.default_rng(10**6 + seed); n = int(np.log2(N))
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing='ij'); h = np.zeros((N, N), bool)
    for l in range(c, L + 1):
        B = rng.random((4**l, 4**l)) < p; h |= B[i >> (n - 2*l), j >> (n - 2*l)]
    return h
def carpet(P, w, N, L, seed, c=1, inj=lambda d: d):
    n = int(np.log2(N)); i, j = np.meshgrid(np.arange(N), np.arange(N), indexing='ij'); m = (1 << w) - 1
    s = np.full((N, N), seed & m, dtype=np.uint64); h = np.zeros((N, N), bool)
    for l in range(1, L + 1):
        d = (((i >> (n - 2*l)) & 3) * 4 + ((j >> (n - 2*l)) & 3)).astype(np.uint64)
        s = P(s ^ inj(d) ^ U((0x9e3779b9 * l) & m))
        if l >= c: h |= (s >> U(w - 2)) == 0
    return h
_P = None
def _init(spec):
    global _P; import perms; f, kw = spec; _P = getattr(perms, f)(**kw)
def _job(a):
    c, sd = a; P, w = _P[0], _P[1]; inj = _P[3] if len(_P) > 3 else (lambda d: d); h = carpet(P, w, 64, 3, sd, c, inj); k = keff(np.where(h, 1e-4, 1.0)); return c, (k[0,0]+k[1,1])/2
def run(f, S=1000, **kw):
    import perms; P, w, tof = getattr(perms, f)(**kw)[:3]
    seeds = np.random.default_rng(int(os.environ.get('SEEDSET', 31337))).integers(0, 1 << w, S, dtype=np.uint64)
    with Pool(4, initializer=_init, initargs=((f, kw),)) as pool:
        R = pool.map(_job, [(c, int(s)) for c in (1, 2) for s in seeds])
    out = []
    for c in (1, 2):
        k = np.array([r[1] for r in R if r[0] == c]); m, se, cv = k.mean(), k.std()/np.sqrt(S), k.std()/k.mean()
        z = (m - IID[c][0]) / np.hypot(se, IID[c][1]); out.append('c=%d mean %.4f (z=%+.1f) CV %.3f [iid %.3f]' % (c, m, z, cv, IID[c][2]))
    print('%-40s Toffoli/P=%4d | %s' % (f + str(kw), tof, ' | '.join(out)), flush=True)
if __name__ == '__main__':
    import ast
    for arg in sys.argv[1:]:
        f, kw = arg.split(':', 1) if ':' in arg else (arg, '{}'); run(f, **ast.literal_eval(kw))
