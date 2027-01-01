import numpy as np
from oracle import chi
from check_readout import operators, ae_samples
from check_lsq_readout import filter_poly

N, L, c, rho, eps = 16, 2, 2, 10.0, 1e-2
f, d = filter_poly(rho, eps / 3)
V, Wd = operators(N); n = N * N
ehat = np.sqrt(Wd) * np.tile([1.0, 0.0], 4 * n)

Z, kex = [], []
for s in np.random.default_rng(7).integers(0, 2**32, 64):
    x = [chi(i, j, int(s), N, L, c) for i in range(N) for j in range(N)]
    St = np.repeat(np.where(x, 1 / rho, 1.0), 8)
    H, g = np.sqrt(St)[:, None] * V, np.sqrt(St) * ehat
    U, sig, _ = np.linalg.svd(H, full_matrices=False)
    r = sig > 1e-8; b = U[:, r].T @ g
    Z.append(g @ g - (1 - f(sig[r])) @ b**2); kex.append(g @ g - b @ b)

A = np.mean(Z); Nae = int(np.ceil(3 * np.pi / eps))
Ahat = np.median(ae_samples(A, Nae, 5, np.random.default_rng(1)))
print(f"degree = {d}, N_ae = {Nae}, queries = {(2*Nae - 1)*d}")
print(f"A = {A:.5f}, A_hat = {Ahat:.5f}")
print(f"mean k_eff/k_max: exact {np.mean(kex):.5f}, estimate {Ahat:.5f}")
