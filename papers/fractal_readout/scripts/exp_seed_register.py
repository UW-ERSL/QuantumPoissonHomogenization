"""Section 7: readout circuit with the seed register and the geometry oracle in the circuit, with the hash scaled
down to w = 4 seed qubits (oracle_small.py), so that all 2^w = 16 seeds are in superposition in one run.
The all-zero amplitude must equal the average over the 16 seeds of the filtered value g_s^T Phi(H_s H_s^T) g_s.
Every gate, including U_V and the oracle, is simulated by Qiskit Aer.
Usage: python3 exp_seed_register.py [eps_p] (paper: 1/300)."""
import sys, math, time

from circuit_pipeline import *
from oracle_small import SmallHash
from oracle import run_basis
from qsp_phases import find_phases
from check_readout import operators
from check_lsq_readout import filter_poly
from solver import keff
from qiskit import transpile
from qiskit_aer import AerSimulator

N, L, c, Wseed = 16, 2, 2, 4
rho = 10.0; eps_p = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-2 / 3; delta = 1e-3
n = 2 * int(math.log2(N)); nn = N * N; h = n // 2
hsh = SmallHash(W=Wseed)
V, Wd = operators(N)
f0, deg = filter_poly(rho, eps_p); f = lambda x: (1 - delta) * f0(x)
phases, perr, _ = find_phases(f, deg)
print(f"N={N} L={L} c={c} w={Wseed} rho={rho:g} eps_p={eps_p:.4g}: filter degree {deg}, phase fit error {perr:.1e}")

# oracle: check against the classical hash on every (element, seed) basis state
orc = hsh.oracle(N, L, c); bad = 0
for s in range(1 << Wseed):
    for i in range(N):
        for j in range(N):
            b = [(i >> k) & 1 for k in range(h)] + [(j >> k) & 1 for k in range(h)] + [(s >> k) & 1 for k in range(Wseed)] + [0, 0]
            o = run_basis(orc, b); bad += (o[:-1] != b[:-1]) or (o[-1] != hsh.chi(i, j, s, N, L, c))
assert bad == 0
print(f"oracle: {orc.num_qubits} qubits, {orc.count_ops().get('ccx', 0)} Toffoli; matches the classical hash on all {16 * nn} basis states")

# qubits: loc 0-3, node 4..4+n-1 (j bits low, i bits high), lH, lP, q, re, lP2, seed r (w), flag f, output y
lH, lP, q, re, lP2 = 4 + n, 5 + n, 6 + n, 7 + n, 8 + n
r = list(range(9 + n, 9 + n + Wseed)); fq, yq = 9 + n + Wseed, 10 + n + Wseed; nq = 11 + n + Wseed
node = list(range(4, 4 + n)); loc = [0, 1, 2, 3]
orc_q = node[h:] + node[:h] + r + [fq, yq]                      # oracle order: i, j, r, f, y

def US(lcu):
    """Sigma~^{1/2} block on (node, lcu), reading the seed: gamma0 I + gamma1 R_chi with R_chi = oracle, CZ, oracle."""
    g0 = (1 + rho ** -0.5) / 2; th = 2 * math.acos(math.sqrt(g0))
    qc = QuantumCircuit(nq); qc.ry(th, lcu)
    qc.compose(orc, orc_q, inplace=True); qc.cz(lcu, yq); qc.compose(orc, orc_q, inplace=True)
    qc.ry(-th, lcu); return qc

UV = build_UV(V, n)
UH = QuantumCircuit(nq); UH.compose(UV, loc + node, inplace=True); UH.compose(US(lH), inplace=True); UHd = UH.inverse()
qc = QuantumCircuit(nq)
qc.h(r)                                                         # all 2^w seeds
qc.h(node); qc.h([1, 2])                                        # e_hat
qc.compose(US(lP), inplace=True)
qc.h(re)
Pi_in, Pi_out = loc + [lH], [3, lH]
for m in range(deg):
    if m % 2 == 0: qc.compose(UHd, inplace=True); proj_phase(qc, phases[deg - 1 - m], Pi_in, q, re)
    else:          qc.compose(UH, inplace=True);  proj_phase(qc, phases[deg - 1 - m], Pi_out, q, re)
qc.h(re)
qc.compose(US(lP2).inverse(), inplace=True)
qc.h([1, 2]); qc.h(node); qc.h(r)

t0 = time.time(); tq = transpile(qc, basis_gates=['cx', 'u'], optimization_level=1); ops = tq.count_ops(); t1 = time.time()
print(f"circuit: {tq.num_qubits} qubits, cx {ops.get('cx', 0)}, u {ops.get('u', 0)}; transpile {t1 - t0:.0f}s", flush=True)
sim = AerSimulator(method='statevector'); tq.save_statevector()
amp = sim.run(tq).result().get_statevector().data[0]; t2 = time.time()
print(f"simulation {t2 - t1:.0f}s", flush=True)

ehat = np.sqrt(Wd) * np.tile([1.0, 0.0], 4 * nn); REF, KX = [], []
for s in range(1 << Wseed):
    chi = np.array([[hsh.chi(i, j, s, N, L, c) for j in range(N)] for i in range(N)]).ravel()
    St = np.repeat(np.where(chi, 1 / rho, 1.0), 8); H = np.sqrt(St)[:, None] * V; g = np.sqrt(St) * ehat
    U_, sv, _ = np.linalg.svd(H, full_matrices=False); sv = np.minimum(sv, 1.0); cc = U_.T @ g
    REF.append(f(0.0) * (g @ g - cc @ cc) + np.sum(f(sv) * cc * cc))
    KX.append(keff(np.where(chi.reshape(N, N), 1 / rho, 1.0))[0, 0])
    print(f"seed {s:2d}: inclusions {chi.mean():.3f}; filtered value {REF[-1]:.10f}; k_eff/k_max {KX[-1]:.6f}")
REF, KX = np.array(REF), np.array(KX)
print(f"circuit amplitude {amp.real:.10f} (imag {amp.imag:.1e}); mean filtered value {REF.mean():.10f}; |diff| {abs(amp - REF.mean()):.1e}")
print(f"mean k_eff/k_max {KX.mean():.6f}; |amplitude - mean k_eff/k_max| {abs(amp.real - KX.mean()):.1e} (eps_p = {eps_p:.4g}); "
      f"distinct k_eff values {len(np.unique(np.round(KX, 8)))}; seed std {KX.std():.4f}")
assert abs(amp - REF.mean()) < 1e-9 and abs(amp.real - KX.mean()) <= eps_p
print("all seed-register claims asserted")
