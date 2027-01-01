"""Section 7.3: Toffoli count of the readout at N = 1024 (L = 5, c = 2), median of 5 amplitude-estimation runs.
Inverse readout: one query to U_M = U_V^dag U_Sigma U_V = two U_V (44,462 Toffoli each at F = 45
[suresh2026preconditioning], an upper bound for eps_p >= 1e-6) + two geometry-oracle calls (333 each).
Projector readout: one query to U_Y = U_Sigma^{1/2} U_V = one U_V + two oracle calls."""
import numpy as np, math
from check_readout import q_poly
from check_lsq_readout import filter_poly
TV, TO = 44462, 333
TM, TY = 2 * TV + 2 * TO, TV + 2 * TO
print(f"Toffoli per query: U_M {TM}, U_Y {TY}")
for rho in (10.0, 100.0):
    for e in (1e-1, 1e-2, 1e-3):
        q, D, al = q_poly(rho, e / 3); Nae = int(np.ceil(3 * np.pi * al / e)); Q = 5 * (2 * Nae - 1) * D
        f, d = filter_poly(rho, e / 3); Nl = math.ceil(3 * math.pi / e); Ql = 5 * (2 * Nl - 1) * d
        print(f"rho={rho:5.0f} eps={e:6.0e} inverse: D={D:5d} alpha_q={al:8.2f} N_ae={Nae:9d} queries(x5)={Q:.3e} "
              f"Toffoli={Q*TM:.3e} | projector: 2t={d:4d} N_ae={Nl:6d} queries(x5)={Ql:.3e} Toffoli={Ql*TY:.3e} "
              f"| ratio {Q*TM/(Ql*TY):.0f}")
