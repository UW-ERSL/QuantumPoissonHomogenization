"""Section 5.2: least-squares (projector) readout of the ensemble-mean effective permeability.
With Y_s = Sigma~_s^{1/2} V and g_s = Sigma~_s^{1/2} ehat, asserts for 64 seeds (p = 1/4, c = 2, rho = 10) at N = 16, 64:
  1. per seed: g^T (I - Pi_Y) g = k_eff,s / k_max (flux FEM solver), computed from the eigenpairs of M_s = Y^T Y;
  2. the filter f(x) = T_t(z(x^2)) / T_t(z(0)), z(y) = (1 + a^2 - 2y)/(1 - a^2), a = rho^{-1/2},
     t = ceil(sqrt(rho)/2 ln(2/eps_p)), satisfies f(0) = 1, |f| <= 1 on [0,1], |f| <= eps_p on [a,1];
  3. A = E_s[g^T f(Y Y^T) g] is within eps_p of E_s[k_eff]/k_max, and A > 0;
  4. amplitude estimation with N_ae = ceil(3 pi / eps) (exact output distribution): error <= 2 eps/3 with
     probability >= 8/pi^2, median of 5 with probability >= 0.95;
and prints the degree 2t, N_ae and the query count (2 N_ae - 1) 2t, against the inverse readout of check_readout.py."""
import sys, math

import numpy as np
from solver import keff
from harness import carpet
from check_readout import operators, ae_samples, q_poly, P, w, inj


def filter_poly(rho, eps_p):
    a = rho ** -0.5; t = math.ceil(0.5 * math.sqrt(rho) * math.log(2 / eps_p))
    z0 = (1 + a * a) / (1 - a * a)
    def T(z):
        z = np.asarray(z, float)
        return np.where(np.abs(z) <= 1, np.cos(t * np.arccos(np.clip(z, -1, 1))),
                        np.sign(z) ** t * np.cosh(t * np.arccosh(np.maximum(np.abs(z), 1))))
    def f(x):
        return T((1 + a * a - 2 * np.asarray(x) ** 2) / (1 - a * a)) / T(z0)
    return f, 2 * t


def eig_data(N, L, rho, seeds):
    """Per seed: eigenvalues lam of M_s and coefficients c = U^T psi, sbar_s, FEM k_eff,s (cached)."""
    cache = f'/tmp/lsq_cache_N{N}_rho{rho:g}.npz'
    try:
        d = np.load(cache); return d['lam'], d['c'], d['sbar'], d['kex']
    except FileNotFoundError:
        pass
    V, Wd = operators(N); n = N * N; ehat = np.sqrt(Wd) * np.tile([1.0, 0.0], 4 * n)
    LAM, CC, SB, KX = [], [], [], []
    for s in seeds:
        chi = carpet(P, w, N, L, s, 2, inj); St = np.repeat(np.where(chi, 1 / rho, 1.0), 8)
        lam, U = np.linalg.eigh(V.T @ (St[:, None] * V)); psi = V.T @ (St * ehat)
        LAM.append(lam); CC.append(U.T @ psi); SB.append(ehat @ (St * ehat))
        KX.append(keff(np.where(chi, 1 / rho, 1.0))[0, 0])
    out = tuple(map(np.array, (LAM, CC, SB, KX))); np.savez(cache, lam=out[0], c=out[1], sbar=out[2], kex=out[3])
    return out


def readout_amplitudes(lam, c, sbar, f):
    """g^T f(Y Y^T) g = sbar - sum_i (1 - f(sigma_i)) (u_i^T g)^2, with sigma_i^2 = lam_i, (u_i^T g)^2 = c_i^2 / lam_i."""
    pos = lam > 1e-12
    sig = np.sqrt(np.where(pos, lam, 1.0)); proj = np.where(pos, c * c / np.where(pos, lam, 1.0), 0.0)
    exact = sbar - proj.sum(axis=1)
    filt = sbar - ((1 - f(sig)) * proj).sum(axis=1)
    return exact, filt


if __name__ == '__main__':
    rho, eps = 10.0, 1e-2; eps_p = eps / 3
    f, deg = filter_poly(rho, eps_p)
    x = np.linspace(0, 1, 2_000_001); a = rho ** -0.5
    assert abs(f(0.0) - 1) < 1e-12 and np.abs(f(x)).max() <= 1 + 1e-12 and np.abs(f(x[x >= a])).max() <= eps_p  # claim 2
    _, D, al = q_poly(rho, eps_p)
    Nae = math.ceil(3 * math.pi / eps); Nae_inv = math.ceil(3 * math.pi * al / eps)
    print(f"rho={rho:g} eps={eps:g}: filter degree 2t={deg}, max|f| on [rho^-1/2,1] = {np.abs(f(x[x >= a])).max():.2e}; "
          f"N_ae={Nae}, queries={(2 * Nae - 1) * deg} (inverse readout: D={D}, alpha_q={al:.2f}, "
          f"N_ae={Nae_inv}, queries={(2 * Nae_inv - 1) * D})")
    seeds = [int(s) for s in np.random.default_rng([5, 5]).integers(0, 1 << 32, 64)]
    p8 = 8 / np.pi ** 2; p_med = sum(math.comb(5, k) * p8 ** k * (1 - p8) ** (5 - k) for k in (3, 4, 5))
    for N, L in ((16, 2), (64, 3)):
        lam, c, sbar, kex = eig_data(N, L, rho, seeds)
        exact, filt = readout_amplitudes(lam, c, sbar, f)
        assert np.abs(exact - kex).max() < 1e-9                                  # claim 1
        A = filt.mean(); target = kex.mean()
        assert abs(A - target) <= eps_p and A > 0                                 # claim 3
        Ah = ae_samples(A, Nae, 4000, np.random.default_rng(1)); err = np.abs(Ah - target)
        frac = np.mean(err <= 2 * eps / 3)
        med = np.median(Ah.reshape(-1, 5), axis=1); frac5 = np.mean(np.abs(med - target) <= 2 * eps / 3)
        assert frac >= p8 and frac5 >= p_med                                      # claim 4
        print(f"N={N:3d} L={L}: max per-seed |g^T(I-Pi)g - k_eff| = {np.abs(exact - kex).max():.1e}; "
              f"mean k_eff/k_max={target:.5f}, A={A:.5f}, |A - mean|={abs(A - target):.1e}; "
              f"P(err<=2eps/3)={frac:.3f} (>= {p8:.3f}), median of 5: {frac5:.4f} (>= {p_med:.3f})")
    print("all Section 5.2 claims asserted")
