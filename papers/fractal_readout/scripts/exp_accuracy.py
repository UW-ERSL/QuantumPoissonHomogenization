"""Section 7.2: readout error versus tolerance eps, for 64 seeds (p = 1/4, c = 2, rho = 10), N = 16 and 64.
For each eps: D, alpha_q, N_ae, queries (2 N_ae - 1) D, polynomial error |E sbar - alpha_q A - mean k_eff|,
and the 95th percentile of the error of the median of 5 AE runs (2000 trials, exact AE output distribution).
Classical reference: number of FEM solves for a 95% Monte Carlo confidence half-width eps, (1.96 std / eps)^2."""
import sys

import numpy as np
from check_readout import operators, q_poly, ae_samples, P, w, inj
from harness import carpet
from solver import keff
rho = 10.0; EPS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)
polys = {e: q_poly(rho, e / 3) for e in EPS}
seeds = [int(s) for s in np.random.default_rng([5, 5]).integers(0, 1 << 32, 64)]
for N, L in ((16, 2), (64, 3)):
    V, Wd = operators(N); n = N * N; ehat = np.sqrt(Wd) * np.tile([1.0, 0.0], 4 * n)
    sbar, kex, Zs = [], [], {e: [] for e in EPS}
    for s in seeds:
        chi = carpet(P, w, N, L, s, 2, inj); St = np.repeat(np.where(chi, 1 / rho, 1.0), 8)
        psi, sb = V.T @ (St * ehat), ehat @ (St * ehat)
        lam, U = np.linalg.eigh(V.T @ (St[:, None] * V) + sb / n); a = U.T @ psi
        sbar.append(sb); kex.append(keff(np.where(chi, 1 / rho, 1.0))[0, 0])
        for e in EPS:
            q, D, al = polys[e]; Zs[e].append(a @ (q(lam) * a) / al)
    sbar, kex = np.array(sbar), np.array(kex); target = kex.mean()
    print(f"N={N} L={L}: mean k_eff/k_max {target:.5f}, seed std {kex.std(ddof=1):.4f}", flush=True)
    for e in EPS:
        q, D, al = polys[e]; A = np.mean(Zs[e]); Nae = int(np.ceil(3 * np.pi * al / e))
        perr = abs(sbar.mean() - al * A - target)
        Ah = np.median(ae_samples(A, Nae, 5 * 2000, np.random.default_rng(3)).reshape(-1, 5), axis=1)
        err = np.abs(sbar.mean() - al * Ah - target); p95 = np.quantile(err, 0.95)
        assert perr <= e / 3 and p95 <= 2 * e / 3
        nmc = (1.96 * kex.std(ddof=1) / e) ** 2
        print(f"  eps={e:6.0e} D={D:5d} alpha_q={al:7.2f} N_ae={Nae:8d} queries={(2*Nae-1)*D:.3e} "
              f"(x5 runs {5*(2*Nae-1)*D:.3e}) poly err={perr:.1e} AE median-of-5 p95 err={p95:.2e} "
              f"(p95/eps={p95/e:.3f}) MC solves for same 95% half-width={nmc:.0f}", flush=True)
