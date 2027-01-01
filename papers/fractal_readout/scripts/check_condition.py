"""Section 4: condition number of the preconditioned operator M over the random ensemble.
For each grid, seed and contrast, prints kappa(M) on the zero-mean subspace (bounded by rho,
Proposition 1) and kappa(K^chi) on the same subspace (grows with N^2 and rho)."""
import sys

import numpy as np, scipy.sparse as sp, scipy.linalg as sl
from solver import conn, BS
import perms; from harness import carpet

P, w, _, inj = perms.feistel_mix(R=4, inject='spread', ands_per_round=8)[:4]

def operators(N):
    h = 1.0 / N; n = N * N; C = conn(N); rows, cols, vals = [], [], []
    for e in range(n):
        for g, B in enumerate(BS):
            for d in range(2):
                for a in range(4):
                    rows.append((4 * e + g) * 2 + d); cols.append(C[e, a]); vals.append(B[d, a] / h)
    G = sp.csr_matrix((vals, (rows, cols)), shape=(8 * n, n))
    return G, np.full(8 * n, h * h / 4)

if __name__ == '__main__':
    for N, L in ((16, 2), (64, 3)):
        G, Wd = operators(N); n = N * N
        K = (G.T @ sp.diags(Wd) @ G).toarray()
        Z = sl.null_space(np.ones((1, n)))                 # orthonormal basis of zero-mean vectors
        Kz = Z.T @ K @ Z
        for seed in (11, 22, 33):
            s = int(np.random.default_rng([seed, 7]).integers(0, 1 << 32))
            chi = carpet(P, w, N, L, s, 2, inj)
            for rho in (1e1, 1e4):
                Sig = np.repeat(np.where(chi, 1 / rho, 1.0), 8)
                Kc = Z.T @ (G.T @ sp.diags(Wd * Sig) @ G).toarray() @ Z
                lm = sl.eigh(Kc, Kz, eigvals_only=True)      # spectrum of M on the zero-mean subspace
                lk = np.linalg.eigvalsh(Kc)
                kM, kK = lm.max() / lm.min(), lk.max() / lk.min()
                print(f"N={N:3d} L={L} seed={seed} frac={chi.mean():.3f} rho={rho:6.0e}  "
                      f"kappa(M)/rho={kM / rho:.6f}  kappa(K^chi)={kK:.3e}  spec(M)=[{lm.min():.3e},{lm.max():.6f}]")
                assert kM <= rho * (1 + 1e-8) and lm.max() <= 1 + 1e-10
