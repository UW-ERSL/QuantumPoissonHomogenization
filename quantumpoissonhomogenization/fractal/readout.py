"""readout -- the two readouts of Section 5 in the reference implementation, in which classical linear
algebra stands in for each quantum step.

    q_poly(rho, eps_p)          inverse polynomial q of the inverse readout: (q, degree D_q, alpha_q = max |q|)
    filter_poly(rho, eps_p)     Chebyshev filter Phi of the projector readout: (Phi, degree D_Phi)
    eig_data(N, L, rho, seeds)  per seed: spectrum of M_s, coefficients of psi_s, sbar_s, FE k_eff,s
    readout_amplitudes(...)     exact g^T (I - Pi_H) g and filtered g^T Phi(H H^T) g per seed
    ae_samples(A, M, runs, rng) outcomes of amplitude estimation, sampled from its exact distribution
"""
import math
import os
import tempfile

import numpy as np

from .fem import keff, operators, ehat
from .hashing import carpet


def q_poly(rho, eps_p):
    a = 1 / rho ** 2; s = (1 + a) / (1 - a); t = int(np.ceil(0.5 * rho * np.log(2 / eps_p)))
    Ts = np.cosh(t * np.arccosh(s))

    def q(x):
        z = (1 + a - 2 * x ** 2) / (1 - a)
        Tz = np.where(np.abs(z) <= 1, np.cos(t * np.arccos(np.clip(z, -1, 1))),
                      np.cosh(t * np.arccosh(np.maximum(np.abs(z), 1))))
        return (1 - Tz / Ts) / x
    x = np.linspace(1e-9, 1.0, 2_000_001)
    return q, 2 * t - 1, float(np.abs(q(x)).max())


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


def sigma_tilde(chi, rho):
    """Diagonal of Sigma~_s at the 8 N^2 quadrature entries: 1 in the matrix, 1/rho in inclusions."""
    return np.repeat(np.where(np.ravel(chi), 1 / rho, 1.0), 8)


def eig_data(N, L, rho, seeds, c=2):
    """Per seed: eigenvalues lam of M_s = H_s^T H_s, coefficients U^T psi_s, sbar_s and FE k_eff,s / k_max.
    Cached in the temporary folder, keyed by N, L, rho and the seeds."""
    key = abs(hash((N, L, rho, c, tuple(seeds)))) % 10 ** 12
    cache = os.path.join(tempfile.gettempdir(), f"fractal_eig_N{N}_{key}.npz")
    if os.path.exists(cache):
        d = np.load(cache); return d["lam"], d["c"], d["sbar"], d["kex"]
    V, _ = operators(N); e = ehat(N)
    LAM, CC, SB, KX = [], [], [], []
    for s in seeds:
        x = carpet(N, L, s, c); St = sigma_tilde(x, rho)
        lam, Um = np.linalg.eigh(V.T @ (St[:, None] * V)); psi = V.T @ (St * e)
        LAM.append(lam); CC.append(Um.T @ psi); SB.append(e @ (St * e))
        KX.append(keff(np.where(x, 1 / rho, 1.0))[0, 0])
    out = tuple(map(np.array, (LAM, CC, SB, KX)))
    np.savez(cache, lam=out[0], c=out[1], sbar=out[2], kex=out[3])
    return out


def readout_amplitudes(lam, c, sbar, f):
    """g^T f(H H^T) g = sbar - sum_i (1 - f(sigma_i)) (u_i^T g)^2, sigma_i^2 = lam_i, (u_i^T g)^2 = c_i^2 / lam_i."""
    pos = lam > 1e-12
    sig = np.sqrt(np.where(pos, lam, 1.0)); proj = np.where(pos, c * c / np.where(pos, lam, 1.0), 0.0)
    exact = sbar - proj.sum(axis=1)
    filt = sbar - ((1 - f(sig)) * proj).sum(axis=1)
    return exact, filt


def ae_samples(A, M, runs, rng):
    """Estimates of A >= 0 from amplitude estimation with M grid points (Brassard et al.), exact distribution."""
    om = np.arcsin(A) / np.pi; y = np.arange(M)

    def qpe(wv):
        dl = wv - y / M; s = np.sin(np.pi * dl)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(s) < 1e-15, 1.0, np.sin(M * np.pi * dl) ** 2 / (M ** 2 * s ** 2))
    Pr = 0.5 * (qpe(om) + qpe(1 - om)); Pr /= Pr.sum()
    return np.sin(np.pi * rng.choice(M, size=runs, p=Pr) / M)


def p_median5():
    """Probability that the median of 5 runs succeeds when one run succeeds with probability 8 / pi^2."""
    p8 = 8 / np.pi ** 2
    return sum(math.comb(5, k) * p8 ** k * (1 - p8) ** (5 - k) for k in (3, 4, 5))


# ----- run-time model of Section 7 -------------------------------------------------
T_OP, T_TOF = 330e-12, 170e-6         # one classical operation on one core; one Toffoli gate [babbush2021focus]
SIGMA, C_CL = 0.026, 1e3              # seed standard deviation at N = 64; operations per unknown of one solve


C_UV = 3.0                            # block error of the compiled U_V: delta <= C_UV (N + 16) 2^-F (checked, N = 8 to 256)


def uv_bits(N, eps, rho=10.0):
    """Fractional bits F of U_V for the projector readout: the arithmetic share eps/3 of the error budget,
    with the readout error at most 2 D_Phi delta, needs delta <= eps / (6 D_Phi); F is the smallest
    integer with C_UV (N + 16) 2^-F <= eps / (6 D_Phi)."""
    _, d = filter_poly(rho, eps / 3)
    return max(int(math.ceil(math.log2(C_UV * (N + 16) * 6 * d / eps))), int(math.log2(N)))


def uv_toffoli(N, F):
    """Toffoli gates of one application of U_V (compute plus uncompute), from the compiled circuit."""
    from ..isometry import IsometryCircuit
    return IsometryCircuit(int(math.log2(N)), F).resources()["toffoli_total"]


def quantum_toffoli(N, eps, rho=10.0):
    """Toffoli gates of the projector readout, median of 5 runs: 5 (2 N_ae - 1) D_Phi queries to U_H, one query
    = U_V + 2 oracle calls; U_V compiled with F = uv_bits(N, eps, rho); oracle 333 + 68 (L - 5) Toffoli
    (compiled counts)."""
    _, d = filter_poly(rho, eps / 3); Nae = math.ceil(3 * math.pi / eps)
    L = round(math.log(N, 4)); TV = uv_toffoli(N, uv_bits(N, eps, rho)); TO = 333 + 68 * (L - 5)
    return 5 * (2 * Nae - 1) * d * (TV + 2 * TO)


def classical_ops(N, eps, sigma=SIGMA, c_cl=C_CL):
    """Operations of Monte Carlo with (1.96 sigma / eps)^2 solves of c_cl N^2 operations each."""
    return (1.96 * sigma / eps) ** 2 * c_cl * N ** 2
