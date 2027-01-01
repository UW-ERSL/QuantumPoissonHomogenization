"""Section 8.2: run time of Monte Carlo on one classical core (330 ps per operation) and of the projector
readout on a surface-code computer (170 us per Toffoli gate) [babbush2021focus], N x N grid, rho = 10.
Classical: (1.96 sigma / eps)^2 solves (sigma = 0.026, seed std at N = 64 from exp_accuracy.py), each c_cl N^2 operations (c_cl = 1e3).
Quantum: median of 5 runs, 5 (2 N_ae - 1) 2t queries to U_H; one query = U_V + 2 oracle calls.
U_V = 44,462 Toffoli at N = 1024 [suresh2026preconditioning], scaled by (log2 N / 10)^2 (QFT growth, an
assumption that favors the classical side); oracle 333 + 68 (L - 5) Toffoli (compiled counts, Section 6)."""
import math
from check_lsq_readout import filter_poly
SIGMA, C_CL, RHO = 0.026, 1e3, 10.0
T_OP, T_TOF = 330e-12, 170e-6

def quantum(N, eps):
    _, d = filter_poly(RHO, eps / 3); Nae = math.ceil(3 * math.pi / eps)
    L = round(math.log(N, 4)); TV = 44462 * (math.log2(N) / 10) ** 2; TO = 333 + 68 * (L - 5)
    return 5 * (2 * Nae - 1) * d * (TV + 2 * TO)

def classical(N, eps):
    return (1.96 * SIGMA / eps) ** 2 * C_CL * N ** 2

if __name__ == '__main__':
    for eps in (1e-2, 1e-4):
        for N in (2 ** 6, 2 ** 10, 2 ** 14, 2 ** 18, 2 ** 20):
            c, q = classical(N, eps), quantum(N, eps)
            print(f"eps={eps:.0e} N=2^{int(math.log2(N)):2d} classical ops={c:.2e} time={c*T_OP:.2e} s | "
                  f"Toffoli={q:.2e} time={q*T_TOF:.2e} s | ratio {c*T_OP/(q*T_TOF):.2e}")
    # sensitivity: 3D (N^3 unknowns, quantum cost taken equal to 2D) and a larger seed standard deviation
    def first_cross(eps, dim=2, s=1.0):
        for k in range(6, 21):
            N = 2 ** k
            if classical(N, eps) * s * s * N ** (dim - 2) * T_OP > quantum(N, eps) * T_TOF:
                return k, quantum(N, eps) * T_TOF
    for eps in (1e-2, 1e-4):
        k, t = first_cross(eps, dim=3); print(f"3D eps={eps:.0e}: classical slower from N=2^{k}, quantum time {t/86400:.0f} days")
        for sf in (2, 4):
            k, t = first_cross(eps, s=sf); print(f"2D sigma x{sf} eps={eps:.0e}: classical slower from N=2^{k}")
