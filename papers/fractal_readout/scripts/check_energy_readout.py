"""Asserts Equations (eq:keff-discrete) and (eq:keff-precond) of Section 2:
k_eff,11 = kbar - b^T (K^chi)^+ b  and  k_eff,11 / k_max = kbar/k_max - psi^T M^+ psi,
with psi = V^T W^{1/2} Sigma~ E, V = W^{1/2} G (K^+)^{1/2}, M = V^T Sigma~ V.
Checked against the flux-averaged FEM solver of keff_study/ on one random carpet."""
import sys

import numpy as np, scipy.sparse as sp
from solver import keff, conn, BS
import perms; from harness import carpet

P, w, _, inj = perms.feistel_mix(R=4, inject='spread', ands_per_round=8)[:4]
N, L, c, rho = 16, 2, 1, 1e4
chi = carpet(P, w, N, L, 123456789, c, inj); kmax = 1.0; k = np.where(chi, kmax / rho, kmax)
h = 1.0 / N; n = N * N; C = conn(N)
rows, cols, vals = [], [], []
for e in range(n):
    for g, B in enumerate(BS):
        for d in range(2):
            for a in range(4):
                rows.append((4 * e + g) * 2 + d); cols.append(C[e, a]); vals.append(B[d, a] / h)
G = sp.csr_matrix((vals, (rows, cols)), shape=(8 * n, n)).toarray()
Wd = np.full(8 * n, h * h / 4); Sig = np.repeat(k, 8); E = np.tile([1.0, 0.0], 4 * n)
Kchi = G.T @ np.diag(Wd * Sig) @ G; K = G.T @ np.diag(Wd) @ G
b = G.T @ (Wd * Sig * E); kbar = Wd @ (Sig * E * E)
x = np.zeros(n); x[1:] = np.linalg.solve(Kchi[1:, 1:], b[1:])   # pin node 0; b is orthogonal to constants
k_energy = kbar - b @ x
lam, Q = np.linalg.eigh(K); inv_sqrt = np.where(lam > 1e-10 * lam.max(), 1 / np.sqrt(np.abs(lam)), 0)
Kp_half = Q @ np.diag(inv_sqrt) @ Q.T
V = np.diag(np.sqrt(Wd)) @ G @ Kp_half; St = Sig / kmax
M = V.T @ np.diag(St) @ V; psi = V.T @ (np.sqrt(Wd) * St * E)
k_precond = kmax * (kbar / kmax - psi @ np.linalg.pinv(M) @ psi)
k_flux = keff(k)[0, 0]
print(f"N={N} L={L} c={c} rho={rho:g}: flux {k_flux:.12f}  energy {k_energy:.12f}  preconditioned {k_precond:.12f}")
print("||V||_2 =", np.linalg.norm(V, 2), " nonzero spectrum of M in [%.3e, %.3f]" % (np.sort(np.linalg.eigvalsh(M))[1], np.linalg.eigvalsh(M).max()))
assert abs(k_energy - k_flux) < 1e-9 and abs(k_precond - k_flux) < 1e-8
