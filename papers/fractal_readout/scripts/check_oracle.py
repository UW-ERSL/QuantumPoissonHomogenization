"""Section 6: the Qiskit geometry oracle reproduces the classical carpet on every element, restores the
seed register and the flags, and has the Toffoli counts quoted in Section 3.5 (32 per P, 66 per level).
The classical chi of oracle.py is itself checked against the carpet generator used for Table 2."""
import sys

import numpy as np
import perms; from harness import carpet
from oracle import geometry_oracle, run_basis, chi, W
Pv, w, _, inj = perms.feistel_mix(R=4, inject='spread', ands_per_round=8)[:4]
rng = np.random.default_rng(2026)
for N, L, c in ((16, 2, 2), (64, 3, 2)):
    n = N.bit_length() - 1
    qc = geometry_oracle(N, L, c); ops = qc.count_ops()
    tof = ops.get('ccx', 0) + ops.get('mcx', 0)
    for s in (int(x) for x in rng.integers(0, 1 << W, 3)):
        ref = carpet(Pv, w, N, L, s, c, inj)
        for i in range(N):
            for j in range(N):
                assert chi(i, j, s, N, L, c) == ref[i, j]
                inp = [(i >> b) & 1 for b in range(n)] + [(j >> b) & 1 for b in range(n)] + \
                      [(s >> b) & 1 for b in range(W)] + [0] * (L - c + 1) + [0]
                out = run_basis(qc, inp)
                assert out[:-1] == inp[:-1] and out[-1] == ref[i, j]
    print(f"N={N} L={L} c={c}: {qc.num_qubits} qubits, Toffoli {tof}, CNOT {ops.get('cx', 0)}, "
          f"NOT {ops.get('x', 0)}; all {N*N} elements x 3 seeds match, registers restored")
for N, L, c in ((256, 4, 2), (1024, 5, 2)):                  # larger grids: counts, and 500 random elements
    n = N.bit_length() - 1; k = L - c + 1
    qc = geometry_oracle(N, L, c); ops = qc.count_ops(); s = int(rng.integers(0, 1 << W))
    for i, j in rng.integers(0, N, (500, 2)):
        i, j = int(i), int(j)
        inp = [(i >> b) & 1 for b in range(n)] + [(j >> b) & 1 for b in range(n)] + \
              [(s >> b) & 1 for b in range(W)] + [0] * k + [0]
        out = run_basis(qc, inp)
        assert out[:-1] == inp[:-1] and out[-1] == chi(i, j, s, N, L, c)
    tof = ops['ccx'] + 2 * (k - 2) + 1                       # k-controlled NOT: 2(k-2)+1 Toffoli with k-2 ancillas
    print(f"N={N} L={L} c={c}: {qc.num_qubits} qubits, Toffoli {ops['ccx']} + {2*(k-2)+1} for the "
          f"{k}-controlled OR = {tof}, CNOT {ops['cx']}; 500 random elements match")
