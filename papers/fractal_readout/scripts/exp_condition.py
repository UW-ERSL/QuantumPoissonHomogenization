"""Section 7.1: condition numbers under mesh refinement (fixed L = 2) and under level increase (N = 4^L).
kappa(M_s) on the zero-mean subspace (dense generalized eigenproblem, N <= 64) and kappa(K^chi_s)
(sparse, shift-invert for the smallest nonzero eigenvalue, N <= 256); 8 seeds, p = 1/4, c = 2, rho = 1e4."""
import sys

import numpy as np, scipy.sparse as sp, scipy.linalg as sl, scipy.sparse.linalg as sla
from check_condition import operators, P, w, inj
from harness import carpet
rho = 1e4
seeds = [int(x) for x in np.random.default_rng([7, 1]).integers(0, 1 << 32, 8)]
for N, L in ((16, 2), (32, 2), (64, 2), (64, 3), (128, 3), (256, 3), (256, 4)):
    G, Wd = operators(N); n = N * N; G = G.tocsr()
    dense = N <= 64
    if dense:
        K = (G.T @ sp.diags(Wd) @ G).toarray(); Z = sl.null_space(np.ones((1, n))); Kz = Z.T @ K @ Z
    kM, kK = [], []
    for s in seeds:
        chi = carpet(P, w, N, L, s, 2, inj); Sig = np.repeat(np.where(chi, 1 / rho, 1.0), 8)
        Kc = (G.T @ sp.diags(Wd * Sig) @ G).tocsc()
        lmax = sla.eigsh(Kc, k=1, which='LA', return_eigenvectors=False)[0]
        lsm = np.sort(sla.eigsh(Kc, k=2, sigma=-1e-10, which='LM', return_eigenvectors=False))[1]
        kK.append(lmax / lsm)
        if dense:
            lm = sl.eigh(Z.T @ Kc.toarray() @ Z, Kz, eigvals_only=True); kM.append(lm.max() / lm.min())
            assert kM[-1] <= rho * (1 + 1e-8)
    att = f"{sum(k > 0.999 * rho for k in kM)}/8" if dense else "-"
    print(f"N={N:4d} L={L} kappa(K) min {min(kK):.3e} max {max(kK):.3e} | "
          f"kappa(M)/rho max {max(kM)/rho if dense else float('nan'):.6f} attained {att}", flush=True)
