"""Section 7.1, larger grids: kappa(M_s) for N = 128, 256 with K^{+1/2} applied by FFT (K is circulant).
M_s = K^{+1/2} K^chi_s K^{+1/2} on the zero-mean subspace; extreme eigenvalues by Lanczos (eigsh)."""
import sys, time

import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from check_condition import operators, P, w, inj
from harness import carpet
rho = 1e4
seeds = [int(x) for x in np.random.default_rng([7, 1]).integers(0, 1 << 32, 8)]
for N, L in ((128, 3), (256, 3), (256, 4)):
    G, Wd = operators(N); n = N * N; G = G.tocsr(); K = G.T @ sp.diags(Wd) @ G
    e0 = np.zeros(n); e0[0] = 1; lam = np.real(np.fft.fft2((K @ e0).reshape(N, N)))  # circulant symbol
    lam[0, 0] = np.inf; ih = 1 / np.sqrt(lam)
    def Kmh(x): return np.real(np.fft.ifft2(np.fft.fft2(x.reshape(N, N)) * ih)).ravel()
    ks = []
    for s in seeds:
        chi = carpet(P, w, N, L, s, 2, inj); Kc = G.T @ sp.diags(Wd * np.repeat(np.where(chi, 1 / rho, 1.0), 8)) @ G
        Mop = sla.LinearOperator((n, n), matvec=lambda x: Kmh(Kc @ Kmh(x)), dtype=float)
        t = time.time()
        lmax = sla.eigsh(Mop, k=1, which='LA', return_eigenvectors=False, tol=1e-8)[0]
        # smallest eigenvalue on the zero-mean subspace: largest of (lmax I - M) restricted, shift by a constant mode penalty
        Sop = sla.LinearOperator((n, n), matvec=lambda x: lmax * (x - x.mean()) - Mop @ x, dtype=float)
        lmin = lmax - sla.eigsh(Sop, k=1, which='LA', return_eigenvectors=False, tol=1e-10, maxiter=100000)[0]
        ks.append(lmax / lmin); assert ks[-1] <= rho * (1 + 1e-4)
        print(f"N={N} L={L} seed {s}: lmax={lmax:.6f} lmin={lmin:.4e} kappa/rho={ks[-1]/rho:.4f} ({time.time()-t:.0f}s)", flush=True)
    print(f"N={N:4d} L={L} kappa(M)/rho max {max(ks)/rho:.6f} attained {sum(k > 0.999*rho for k in ks)}/8", flush=True)
