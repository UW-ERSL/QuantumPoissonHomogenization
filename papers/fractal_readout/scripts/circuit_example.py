import numpy as np
from oracle import chi
from circuit_pipeline import build_readout
from qsp_phases import find_phases
from check_readout import operators
from check_lsq_readout import filter_poly
from qiskit import transpile
from qiskit_aer import AerSimulator

N, L, c, s, rho = 16, 2, 2, 0x9C6A6A02, 10.0
f, d = filter_poly(rho, 1 / 300)
phases = find_phases(lambda x: 0.999 * f(x), d)[0]
V, Wd = operators(N)
x = np.array([chi(i, j, s, N, L, c) for i in range(N) for j in range(N)])

qc = transpile(build_readout(V, x, rho, phases, 8), basis_gates=['cx', 'u'])
qc.save_statevector()
A = AerSimulator().run(qc).result().get_statevector().data[0].real
print(f"{qc.num_qubits} qubits, {qc.count_ops()['cx']} CNOTs, filter degree {d}")

St = np.repeat(np.where(x, 1 / rho, 1.0), 8)
H, g = np.sqrt(St)[:, None] * V, np.sqrt(St * Wd) * np.tile([1.0, 0.0], 4 * N * N)
U, sig, _ = np.linalg.svd(H, full_matrices=False); b = U[:, sig > 1e-8].T @ g
print(f"circuit A_s = {A:.6f}, exact k_eff/k_max = {g @ g - b @ b:.6f}")
