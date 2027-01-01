"""Gate-level circuit of the projector readout for one seed (seed as a classical label):
U_V (2D QFT, multiplexed state preparation, inverse QFT), U_Sigma^{1/2} (R_y + diagonal reflection R_chi),
QSVT filter with projector-controlled phases and the real-part ancilla, outer U_Sigma^{1/2} and Hadamard preparation.
Qubits (little endian): loc[0..3] (bit0 = gradient component d, bits1-2 = Gauss point g, bit3 = flag),
node[4..4+n-1] (index i*N + j), lH, lP, q, re, lP2 (ancilla of the second copy of U_Sigma^{1/2})."""
import sys, math


import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, UCRYGate, DiagonalGate, RYGate, XGate
from qiskit.quantum_info import Operator

def qft2d(n):
    """2D unitary DFT on the node register: QFT on the j bits (low half) and on the i bits (high half)."""
    qc = QuantumCircuit(n); h = n // 2
    qc.append(QFTGate(h), range(h)); qc.append(QFTGate(h), range(h, n))
    return qc

def local_states(V, F):
    """a_k (16 amplitudes on loc) for each wavenumber k: Fourier block of V, or the flag state at the zero mode."""
    nn = V.shape[1]
    A = (F @ V.reshape(nn, 8 * nn)).reshape(nn, 8, nn)                # (F x I8) V
    diag = np.einsum('klx,kx->kl', A, F.conj())                       # Fourier blocks (k, k)
    rng = np.random.default_rng(0)
    for k in rng.choice(nn, min(nn, 64), replace=False):              # block diagonal in k (sampled rows)
        row = A[k] @ F.conj().T; row[:, k] = 0
        assert np.abs(row).max() < 1e-10, np.abs(row).max()
    del A
    a = np.zeros((nn, 16), complex)
    for k in range(nn):
        v = diag[k]; nv = np.linalg.norm(v)
        if nv < 1e-8: a[k, 8] = 1.0                                   # zero mode -> flag
        else:
            assert abs(nv - 1) < 1e-10; a[k, :8] = v
    return a

def mux_prep(a, n):
    """Circuit on loc (4) + node (n) qubits mapping |0000>_loc |k> to |a_k>|k>: UCRY tree on magnitudes, then a diagonal for phases."""
    nn = a.shape[0]; qc = QuantumCircuit(4 + n)
    p = np.abs(a) ** 2                                                # (nn, 16), index l = bits b3 b2 b1 b0
    for t in (3, 2, 1, 0):
        hi = list(range(t + 1, 4))                                    # already prepared loc bits
        ctrls = list(range(4, 4 + n)) + hi                            # node bits (LSB first), then loc bits above t
        ang = np.zeros(nn * 2 ** len(hi))
        for k in range(nn):
            for pre in range(2 ** len(hi)):                           # value of bits t+1..3 (bit t+1 is LSB of pre)
                mask = [l for l in range(16) if (l >> (t + 1)) == pre]
                p0 = sum(p[k, l] for l in mask if not (l >> t) & 1); p1 = sum(p[k, l] for l in mask if (l >> t) & 1)
                ang[k + nn * pre] = 2 * math.atan2(math.sqrt(p1), math.sqrt(p0))
        qc.append(UCRYGate(list(ang)), [t] + ctrls)
    ph = np.exp(1j * np.angle(a))                                     # diagonal index = l + 16 k
    qc.append(DiagonalGate(list(ph.reshape(-1))), range(4 + n))
    return qc

def build_UV(V, n):
    F = Operator(qft2d(n)).data
    a = local_states(V, F)
    qc = QuantumCircuit(4 + n)
    qc.compose(qft2d(n), range(4, 4 + n), inplace=True)
    qc.compose(mux_prep(a, n), range(4 + n), inplace=True)
    qc.compose(qft2d(n).inverse(), range(4, 4 + n), inplace=True)
    return qc

def build_Usig_half(chi, rho, n):
    """On (node n qubits, lcu): block gamma0 I + gamma1 R_chi = Sigma~^{1/2} (1 in matrix, rho^{-1/2} in inclusions)."""
    g0 = (1 + rho ** -0.5) / 2; th = 2 * math.acos(math.sqrt(g0))
    qc = QuantumCircuit(n + 1); lc = n
    qc.ry(th, lc)
    d = np.ones(2 ** (n + 1), complex); d[2 ** n + np.flatnonzero(chi)] = -1   # index = node + 2^n * lcu
    qc.append(DiagonalGate(list(d)), range(n + 1))
    qc.ry(-th, lc)
    return qc

def proj_phase(qc, phi, zero_qubits, q, re):
    """e^{i phi (2 Pi - I)} with Pi = all of zero_qubits in |0>, negated phase when re = 1."""
    qc.append(XGate().control(len(zero_qubits), ctrl_state=0), list(zero_qubits) + [q])
    qc.cx(re, q); qc.rz(2 * phi, q); qc.cx(re, q)
    qc.append(XGate().control(len(zero_qubits), ctrl_state=0), list(zero_qubits) + [q])

def build_readout(V, chi, rho, phases, n, UV=None):
    nq = 4 + n + 5; lH, lP, q, re, lP2 = 4 + n, 5 + n, 6 + n, 7 + n, 8 + n
    node = list(range(4, 4 + n)); loc = [0, 1, 2, 3]
    UV = build_UV(V, n) if UV is None else UV
    US = build_Usig_half(chi, rho, n)
    UH = QuantumCircuit(nq); UH.compose(UV, loc + node, inplace=True); UH.compose(US, node + [lH], inplace=True)
    UHd = UH.inverse()
    qc = QuantumCircuit(nq)
    qc.h(node); qc.h([1, 2])                                          # |e_hat>
    qc.compose(US, node + [lP], inplace=True)                         # outer Sigma~^{1/2}: g_s
    qc.h(re)
    Pi_in = loc + [lH]; Pi_out = [3, lH]                              # node space / quadrature space projectors
    d = len(phases)
    for m in range(d):                                                # rightmost factor first
        if m % 2 == 0: qc.compose(UHd, inplace=True); proj_phase(qc, phases[d - 1 - m], Pi_in, q, re)
        else:          qc.compose(UH, inplace=True);  proj_phase(qc, phases[d - 1 - m], Pi_out, q, re)
    qc.h(re)
    qc.compose(US.inverse(), node + [lP2], inplace=True)                # second copy, separate ancilla
    qc.h([1, 2]); qc.h(node)
    return qc
