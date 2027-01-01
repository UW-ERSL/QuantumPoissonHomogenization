"""Section 5: amplitude-estimation readout of the ensemble-mean effective permeability.
For a set of 2^m seeds (standing in for the uniform superposition over all 2^w seeds) on the random
carpet (p = 1/4, c = 2), asserts
  1. per seed: k_eff,s / k_max = sbar_s - psi_s^T Mtilde_s^{-1} psi_s   (against the flux FEM solver),
  2. per seed: |psi_s^T q(Mtilde_s) psi_s - psi_s^T Mtilde_s^{-1} psi_s| <= eps_p,
  3. ensemble amplitude A = 2^-m sum_s psi_s^T q psi_s / C, and E[k_eff]/k_max = E[sbar] - C A to eps_p,
  4. amplitude estimation (Brassard et al., Thm. 12, sampled from its exact output distribution)
     with M = ceil(3 pi C / eps): error of E[sbar] - C A_hat below 2 eps / 3 with probability >= 8/pi^2,
and prints D, C, M and the number of queries (2M - 1) D to the block encoding of M_s."""
import sys

import math
import numpy as np, scipy.sparse as sp
from solver import keff, conn, BS
import perms; from harness import carpet

P, w, _, inj = perms.feistel_mix(R=4, inject='spread', ands_per_round=8)[:4]

def q_poly(rho, eps_p):                                    # polynomial of [suresh2026preconditioning]
    a = 1 / rho ** 2; s = (1 + a) / (1 - a); t = int(np.ceil(0.5 * rho * np.log(2 / eps_p)))
    Ts = np.cosh(t * np.arccosh(s))
    def q(x):
        z = (1 + a - 2 * x ** 2) / (1 - a)
        Tz = np.where(np.abs(z) <= 1, np.cos(t * np.arccos(np.clip(z, -1, 1))),
                      np.cosh(t * np.arccosh(np.maximum(np.abs(z), 1))))
        return (1 - Tz / Ts) / x
    x = np.linspace(1e-9, 1.0, 2_000_001)
    return q, 2 * t - 1, float(np.abs(q(x)).max())

def operators(N):
    h = 1.0 / N; n = N * N; C = conn(N); rows, cols, vals = [], [], []
    for e in range(n):
        for g, B in enumerate(BS):
            for d in range(2):
                for a in range(4):
                    rows.append((4 * e + g) * 2 + d); cols.append(C[e, a]); vals.append(B[d, a] / h)
    G = sp.csr_matrix((vals, (rows, cols)), shape=(8 * n, n)).toarray()
    Wd = np.full(8 * n, h * h / 4)
    lam, Q = np.linalg.eigh(G.T @ (Wd[:, None] * G))
    Kph = Q @ np.diag(np.where(lam > 1e-10 * lam.max(), 1 / np.sqrt(np.abs(lam)), 0)) @ Q.T
    return np.sqrt(Wd)[:, None] * G @ Kph, Wd             # V, diag(W)

def ae_samples(A, M, runs, rng):                           # estimates of A >= 0 from AE on A^2
    om = np.arcsin(A) / np.pi; y = np.arange(M)
    def qpe(wv):
        dl = wv - y / M; s = np.sin(np.pi * dl)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(s) < 1e-15, 1.0, np.sin(M * np.pi * dl) ** 2 / (M ** 2 * s ** 2))
    Pr = 0.5 * (qpe(om) + qpe(1 - om)); Pr /= Pr.sum()
    return np.sin(np.pi * rng.choice(M, size=runs, p=Pr) / M)

if __name__ == '__main__':
    rho, eps, m = 10.0, 1e-2, 6
    eps_p = eps / 3
    q, D, C = q_poly(rho, eps_p)
    print(f"rho={rho:g} eps={eps:g} eps_p={eps_p:.4g}: D={D} C={C:.3f}")
    seeds = [int(s) for s in np.random.default_rng([5, 5]).integers(0, 1 << 32, 2 ** m)]
    for N, L in ((16, 2), (64, 3)):
        V, Wd = operators(N); n = N * N; E = np.tile([1.0, 0.0], 4 * n); ehat = np.sqrt(Wd) * E
        Pi0 = np.full((n, n), 1.0 / n)
        cache = f'/tmp/readout_cache_N{N}.npz'
        try:
            d_ = np.load(cache); sbar, kex, Z = d_['sbar'], d_['kex'], d_['Z']; seeds_loop = []
        except FileNotFoundError:
            seeds_loop = seeds
        if seeds_loop: sbar, kq, kex, Z = [], [], [], []
        for s in seeds_loop:
            chi = carpet(P, w, N, L, s, 2, inj); St = np.repeat(np.where(chi, 1 / rho, 1.0), 8)
            M = V.T @ (St[:, None] * V); psi = V.T @ (St * ehat); sb = ehat @ (St * ehat)
            lam, U = np.linalg.eigh(M + sb * Pi0)                 # Mtilde_s = M_s + sbar_s Pi_0
            assert lam.min() >= 1 / rho - 1e-9 and lam.max() <= 1 + 1e-9
            c_ = U.T @ psi
            exact, poly = c_ @ (c_ / lam), c_ @ (q(lam) * c_)
            k_s = keff(np.where(chi, 1 / rho, 1.0))[0, 0]
            assert abs(sb - exact - k_s) < 1e-9, (sb - exact, k_s)          # claim 1
            assert abs(poly - exact) <= eps_p * exact + 1e-12                # claim 2
            sbar.append(sb); kq.append(sb - poly); kex.append(k_s); Z.append(poly / C)
        if seeds_loop:
            sbar, kex, Z = map(np.array, (sbar, kex, Z)); np.savez(cache, sbar=sbar, kex=kex, Z=Z)
        A = Z.mean(); target = kex.mean(); est = sbar.mean() - C * A
        assert abs(est - target) <= eps_p                                    # claim 3
        Mae = int(np.ceil(3 * np.pi * C / eps)); runs = 4000
        Ah = ae_samples(A, Mae, runs, np.random.default_rng(1))
        err = np.abs(sbar.mean() - C * Ah - target)
        frac = np.mean(err <= 2 * eps / 3)
        med = np.median(Ah.reshape(-1, 5), axis=1); frac5 = np.mean(np.abs(sbar.mean() - C * med - target) <= 2 * eps / 3)
        p8 = 8 / np.pi ** 2; p_med = sum(math.comb(5, k) * p8 ** k * (1 - p8) ** (5 - k) for k in (3, 4, 5))
        assert frac >= p8 and frac5 >= p_med                                 # claim 4 (median of 5: >= 3 of 5 succeed)
        print(f"N={N:3d} L={L} seeds={len(seeds)}: mean k_eff/k_max={target:.5f} (seed std {kex.std():.4f}), "
              f"mean sbar={sbar.mean():.5f}, A={A:.5f}, |E sbar - C A - target|={abs(est - target):.1e} <= eps_p; "
              f"AE M={Mae}, queries (2M-1)D={(2 * Mae - 1) * D:.3e}, P(err<=2eps/3)={frac:.3f} (>= {8/np.pi**2:.3f}), "
              f"median of 5: {frac5:.4f} (>= {p_med:.3f})")
    print("all Section 5 claims asserted")
