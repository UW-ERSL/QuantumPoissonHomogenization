"""quantumpoissonhomogenization.fractal -- ensemble-mean readout of the effective permeability of random
fractal porous media (the paper in papers/fractal_readout).

    fem        periodic Q4 finite elements: k_eff by the flux average, G, W, V = W^{1/2} G (K^+)^{1/2}
    hashing    the random carpet, the reversible hash of Appendix A, candidate permutations, iid reference
    oracle     the geometry oracle as a Qiskit circuit, its 4-bit version, basis-state simulation
    readout    inverse and projector readouts in the reference implementation, amplitude estimation
    circuit    the gate-level readout circuit for one seed and with the seed register, QSVT phases

    from quantumpoissonhomogenization.fractal import carpet, keff
    x = carpet(N=64, L=3, seed=0x9C6A6A02, c=2)
    print(x.mean(), keff(1.0 - 0.9 * x)[0, 0])
"""
from .fem import keff, conn, gradient, operators, ehat, stiffness
from .hashing import (W, P, T, chi, carpet, random_carpet, iid, deterministic_carpet, feistel, feistel_mix,
                      HASH, paper_seeds)
from .oracle import geometry_oracle, run_basis, basis_input, SmallHash
from .readout import (q_poly, filter_poly, sigma_tilde, eig_data, readout_amplitudes, ae_samples,
                      p_median5, quantum_toffoli, classical_ops, T_OP, T_TOF, uv_bits, uv_toffoli)
from .circuit import (build_UV, build_Usig_half, build_readout, build_seed_register_readout, find_phases,
                      filtered_value, qft2d, proj_phase)

__all__ = ["keff", "conn", "gradient", "operators", "ehat", "stiffness", "W", "P", "T", "chi", "carpet",
           "random_carpet", "iid", "deterministic_carpet", "feistel", "feistel_mix", "HASH", "paper_seeds",
           "geometry_oracle", "run_basis", "basis_input", "SmallHash", "q_poly", "filter_poly",
           "sigma_tilde", "eig_data", "readout_amplitudes", "ae_samples", "p_median5", "quantum_toffoli", "classical_ops", "T_OP", "T_TOF", "uv_bits", "uv_toffoli", "build_UV",
           "build_Usig_half", "build_readout", "build_seed_register_readout", "find_phases",
           "filtered_value", "qft2d", "proj_phase"]
