"""Section 7.2, projector readout: error versus tolerance eps for the 64 seeds of check_lsq_readout.py
(p = 1/4, c = 2, rho = 10, N = 64). For each eps: degree 2t, N_ae = ceil(3 pi / eps), queries (x5 runs),
filter error |A - mean k_eff|, and the 95th percentile of the error of the median of 5 AE runs (2000 trials)."""
import numpy as np, math
from check_readout import ae_samples
from check_lsq_readout import filter_poly, eig_data, readout_amplitudes
rho = 10.0; EPS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3)
seeds = [int(s) for s in np.random.default_rng([5, 5]).integers(0, 1 << 32, 64)]
lam, c, sbar, kex = eig_data(64, 3, rho, seeds); target = kex.mean()
print(f"N=64 L=3: mean k_eff/k_max {target:.5f}")
for e in EPS:
    f, d = filter_poly(rho, e / 3); _, filt = readout_amplitudes(lam, c, sbar, f); A = filt.mean()
    Nae = math.ceil(3 * math.pi / e)
    Ah = np.median(ae_samples(A, Nae, 5 * 2000, np.random.default_rng(3)).reshape(-1, 5), axis=1)
    p95 = np.quantile(np.abs(Ah - target), 0.95); perr = abs(A - target)
    assert perr <= e / 3 and p95 <= 2 * e / 3
    print(f"  eps={e:6.0e} degree={d:3d} N_ae={Nae:6d} queries={(2*Nae-1)*d:.3e} (x5 runs {5*(2*Nae-1)*d:.3e}) "
          f"poly err={perr:.1e} AE median-of-5 p95 err={p95:.2e} (p95/eps={p95/e:.3f})", flush=True)
