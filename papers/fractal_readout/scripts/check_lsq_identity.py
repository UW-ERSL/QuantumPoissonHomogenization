"""Section 5 remark: least-squares form of the readout.
Asserts  sbar - psi^T M^+ psi = g^T (I - Pi_Y) g,  Y = Sigma~^{1/2} V,  g = Sigma~^{1/2} ehat,
checks that the nonzero singular values of Y lie in [rho^{-1/2}, 1] (one random carpet, N = 16),
and prints the QSVT degrees rho ln(2/eps_p) + 1 (inverse polynomial of check_readout.q_poly, 2 ceil(rho/2 ln(2/eps_p)) - 1) and 2t with
t = ceil(sqrt(rho)/2 ln(2/eps_p)) (even Chebyshev filter on [rho^{-1/2}, 1])."""
import sys

import numpy as np
from check_readout import operators, P, w, inj
from harness import carpet
import math
N, L, rho = 16, 2, 1e4
V, Wd = operators(N); n = N * N; ehat = np.sqrt(Wd) * np.tile([1.0, 0.0], 4 * n)
chi = carpet(P, w, N, L, 987654321, 2, inj); St = np.repeat(np.where(chi, 1 / rho, 1.0), 8)
M = V.T @ (St[:, None] * V); psi = V.T @ (St * ehat); sbar = ehat @ (St * ehat)
lhs = sbar - psi @ np.linalg.pinv(M, rcond=1e-12, hermitian=True) @ psi
Y = np.sqrt(St)[:, None] * V; g = np.sqrt(St) * ehat
Uy, sv, _ = np.linalg.svd(Y, full_matrices=False); keep = sv > 1e-8; Ur = Uy[:, keep]
rhs = g @ g - (Ur.T @ g) @ (Ur.T @ g)
print(f"N={N} rho={rho:g}: sbar - psi^T M^+ psi = {lhs:.12f}, g^T (I - Pi) g = {rhs:.12f}, "
      f"singular values of Y in [{sv[keep].min():.4e}, {sv[keep].max():.6f}], rho^-1/2 = {rho**-0.5:.4e}")
assert abs(lhs - rhs) < 1e-10 and sv[keep].min() >= rho ** -0.5 * (1 - 1e-9) and sv.max() <= 1 + 1e-9
for r in (10.0, 1e2, 1e4):
    for ep in (1e-2 / 3, 1e-6):
        D_inv = 2 * math.ceil(r / 2 * math.log(2 / ep)) - 1; t = math.ceil(math.sqrt(r) / 2 * math.log(2 / ep))
        print(f"rho={r:g} eps_p={ep:.2g}: inverse degree D = {D_inv}, least-squares degree 2t = {2 * t}")
