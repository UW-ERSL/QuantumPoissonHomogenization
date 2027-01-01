"""Section 7: gate-level readout circuit (projector readout) for one seed at a time, compared with the same filter
applied to the SVD of H_s and with the finite element k_eff. Usage: python3 exp_circuit.py N L nseeds (paper: 16 2 16)."""
import os, sys, math, time

from circuit_pipeline import *
from qsp_phases import find_phases
from check_readout import operators, P, w, inj
from check_lsq_readout import filter_poly
from harness import carpet
from solver import keff
from qiskit import transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

N, L = int(sys.argv[1]), int(sys.argv[2]); nseeds = int(sys.argv[3]) if len(sys.argv) > 3 else 4
rho, eps_p, delta = 10.0, 1e-2 / 3, 1e-3
n = 2 * int(math.log2(N)); nn = N * N
V, Wd = operators(N)
f0, deg = filter_poly(rho, eps_p); f = lambda x: (1 - delta) * f0(x)
phases, perr, _ = find_phases(f, deg)
print(f"N={N} L={L} rho={rho:g} eps_p={eps_p:.4g}: filter degree {deg}, phase fit error {perr:.1e}")

t0 = time.time(); UV = build_UV(V, n); print(f"U_V built in {time.time()-t0:.1f}s")
# check 1: U_V |0000>|x> = V x on the flag-0 subspace, for a random x orthogonal to the constant
rng = np.random.default_rng(0); x = rng.normal(size=nn); x -= x.mean(); x /= np.linalg.norm(x)
psi = np.zeros(16 * nn, complex); psi[16 * np.arange(nn)] = x
out = Statevector(psi).evolve(UV).data.reshape(nn, 16)
err_v = max(np.abs(out[:, :8].reshape(-1) - V @ x).max(), np.abs(out[:, 8:]).max())
print(f"check U_V: max |U_V x - V x| = {err_v:.1e}")

sim = AerSimulator(method='statevector')
seeds = [int(s) for s in np.random.default_rng([5, 5]).integers(0, 1 << 32, 64)][:nseeds]
ehat = np.sqrt(Wd) * np.tile([1.0, 0.0], 4 * nn)
AS, KX, ATT = [], [], []
for s in seeds:
    chi = carpet(P, w, N, L, s, 2, inj).ravel()
    qc = build_readout(V, chi, rho, phases, n, UV=UV)
    t0 = time.time()
    tq = transpile(qc, basis_gates=['cx', 'u'], optimization_level=1) if '--native' not in sys.argv else transpile(qc, sim)
    ops = tq.count_ops(); t1 = time.time()
    tq.save_statevector()
    amp = sim.run(tq).result().get_statevector().data[0]; t2 = time.time()
    # reference: same filter on the singular values of H_s
    St = np.repeat(np.where(chi, 1 / rho, 1.0), 8); H = np.sqrt(St)[:, None] * V; g = np.sqrt(St) * ehat
    U_, sv, _ = np.linalg.svd(H, full_matrices=False)
    sv = np.minimum(sv, 1.0); c = U_.T @ g; ref = f(0.0) * (g @ g - c @ c) + np.sum(f(sv) * c * c)
    exact = g @ g - np.sum((c * c)[sv > 1e-8])
    kex = keff(np.where(chi.reshape(N, N), 1 / rho, 1.0))[0, 0]
    print(f"seed {s:10d}: inclusions {chi.mean():.3f}; circuit A_s = {amp.real:.10f} (imag {amp.imag:.1e}); "
          f"reference {ref:.10f}; |diff| = {abs(amp - ref):.1e}; g^T(I-Pi)g = {exact:.6f}; k_eff/k_max = {kex:.6f}; rho*sigma_min^2 = {rho*np.min(sv[sv>1e-8])**2:.6f}; "
          f"qubits {tq.num_qubits}, cx {ops.get('cx',0)}, u {ops.get('u',0)}; transpile {t1-t0:.0f}s, sim {t2-t1:.0f}s", flush=True)
    assert abs(amp - ref) < 1e-9 and abs(amp.real - kex) <= eps_p                 # circuit = filter; filter error <= eps_p
    ATT.append(abs(rho * np.min(sv[sv > 1e-8]) ** 2 - 1) < 1e-6)                  # kappa(M_s) = rho attained?
    AS.append(amp.real); KX.append(kex)
AS, KX = np.array(AS), np.array(KX)
assert abs(AS.mean() - KX.mean()) <= eps_p
B = dict(basis_gates=['cx', 'u'], optimization_level=1, qubits_initially_zero=False)
nq = 4 + n + 5; lH, q, re = 4 + n, 6 + n, 7 + n
qf = transpile(qft2d(n), **B).count_ops().get('cx', 0)
c = QuantumCircuit(nq); proj_phase(c, 0.3, [0, 1, 2, 3, lH], q, re); pin = transpile(c, **B).count_ops().get('cx', 0)
c = QuantumCircuit(nq); proj_phase(c, 0.3, [3, lH], q, re); pout = transpile(c, **B).count_ops().get('cx', 0)
print(f"ensemble: mean circuit amplitude {AS.mean():.6f}, mean k_eff/k_max {KX.mean():.6f}, |diff| {abs(AS.mean()-KX.mean()):.1e} (eps_p = {eps_p:.4g})")
print(f"CNOTs without the two tables: {deg} x {2*qf} (QFTs) + {deg//2} x ({pin} + {pout}) (phases) = {deg*2*qf + deg//2*(pin+pout)}")
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'exp_circuit.npz'), A=AS, k=KX, eps_p=eps_p)
print(f"kappa(M_s) = rho attained for {sum(ATT)} of {len(ATT)} seeds")
print("all Section 7 claims asserted")

