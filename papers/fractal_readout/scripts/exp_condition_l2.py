"""Section 7.1: mesh refinement at fixed L = 2 (N = 32 ... 256), 8 seeds, rho = 1e4, p = 1/4, c = 2.
kappa(K^chi_s) from sparse extreme eigenvalues; kappa(M_s) with K^{+1/2} applied by FFT (K is circulant).
Also N = 256 with L = 3 and 4 for level independence."""
import sys

import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from check_condition import operators, P, w, inj
from harness import carpet
rho = 1e4
seeds = [int(x) for x in np.random.default_rng([7, 1]).integers(0, 1 << 32, 8)]
for N, L in ((32, 2), (64, 2), (128, 2), (256, 2), (256, 3), (256, 4)):
    G, Wd = operators(N); n = N * N; G = G.tocsr(); K = G.T @ sp.diags(Wd) @ G
    e0 = np.zeros(n); e0[0] = 1; lam = np.real(np.fft.fft2((K @ e0).reshape(N, N))); lam[0, 0] = np.inf
    ih = 1 / np.sqrt(lam)
    def Kmh(x): return np.real(np.fft.ifft2(np.fft.fft2(x.reshape(N, N)) * ih)).ravel()
    kK, kM = [], []
    for s in seeds:
        chi = carpet(P, w, N, L, s, 2, inj)
        Kc = (G.T @ sp.diags(Wd * np.repeat(np.where(chi, 1 / rho, 1.0), 8)) @ G).tocsc()
        lmax = sla.eigsh(Kc, k=1, which='LA', return_eigenvectors=False)[0]
        lsm = np.sort(sla.eigsh(Kc, k=2, sigma=-1e-10, which='LM', return_eigenvectors=False))[1]
        kK.append(lmax / lsm)
        Mop = sla.LinearOperator((n, n), matvec=lambda x: Kmh(Kc @ Kmh(x)), dtype=float)
        mx = sla.eigsh(Mop, k=1, which='LA', return_eigenvectors=False, tol=1e-8)[0]
        Sop = sla.LinearOperator((n, n), matvec=lambda x: mx * (x - x.mean()) - Mop @ x, dtype=float)
        mn = mx - sla.eigsh(Sop, k=1, which='LA', return_eigenvectors=False, tol=1e-10, maxiter=100000)[0]
        kM.append(mx / mn); assert kM[-1] <= rho * (1 + 1e-4)
    print(f"N={N:4d} L={L} kappa(K) min {min(kK):.3e} max {max(kK):.3e} | kappa(M)/rho min {min(kM)/rho:.6f} "
          f"max {max(kM)/rho:.6f}", flush=True)
