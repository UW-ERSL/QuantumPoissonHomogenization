"""Section 8.1: arithmetic operations per unknown of one classical solve, measured with conjugate gradients
preconditioned by smoothed-aggregation algebraic multigrid (PyAMG), random carpet p = 1/4, c = 2, rho = 10,
relative residual 1e-8. Operations per iteration = 2 nnz(A) x cycle complexity (V-cycle) + 10 n (CG vectors)."""
import sys, time

import numpy as np, scipy.sparse as sp, pyamg
from solver import conn, KE, FE
import perms; from harness import carpet
P, w, _, inj = perms.feistel_mix(R=4, inject='spread', ands_per_round=8)[:4]
rho = 10.0
for N, L in [(64, 3), (256, 4), (1024, 5)]:
    ops = []
    for seed in (0x9C6A6A02, 0x12345678, 0x0BADF00D):
        hole = carpet(P, w, N, L, seed, c=2, inj=inj); k = np.where(hole, 1 / rho, 1.0).ravel()
        C = conn(N); n = N * N
        K = sp.csr_matrix(((k[:, None, None] * KE[None]).ravel(), (np.repeat(C, 4, 1).ravel(), np.tile(C, (1, 4)).ravel())), shape=(n, n))
        F = np.zeros(n); np.add.at(F, C.ravel(), (-(k[:, None] * FE[None, :, 0])).ravel())
        K = K[1:, 1:].tocsr(); F = F[1:]
        ml = pyamg.smoothed_aggregation_solver(K, symmetry='symmetric', max_coarse=500)
        res = []; ml.solve(F, tol=1e-8, accel='cg', maxiter=500, residuals=res); its = len(res) - 1
        per_it = 2 * K.nnz * ml.cycle_complexity() + 10 * K.shape[0]
        ops.append(its * per_it / K.shape[0])
        print(f"N={N:5d} seed={seed:#010x} iterations={its:3d} cycle complexity={ml.cycle_complexity():.2f} "
              f"operations per unknown={ops[-1]:.0f}")
    print(f"N={N:5d} mean operations per unknown {np.mean(ops):.0f}")
