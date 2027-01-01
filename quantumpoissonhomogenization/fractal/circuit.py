"""circuit -- the gate-level circuit of the projector readout (Sections 5.2 and 6.3).

    build_UV(V, n)                          U_V: 2D QFT, multiplexed state preparation, inverse QFT
    build_Usig_half(chi, rho, n)            U_Sigma^{1/2} for one seed: R_y, diagonal reflection R_chi, R_y
    build_readout(V, chi, rho, phases, n)   the whole readout for one seed (seed as a classical label)
    build_seed_register_readout(...)        the readout with the seed register and the geometry oracle
    find_phases(f, d)                       QSVT phases (reflection convention) for an even real target f
    filtered_value(V, chi, rho, f)          g_s^T f(H_s H_s^T) g_s from the SVD of H_s, the circuit's target

Qubits (little endian): loc[0..3] (bit 0 = gradient component, bits 1-2 = Gauss point, bit 3 = flag),
node[4..4+n-1] (index i N + j), then lH, lP, q, re, lP2 (ancilla of the second copy of U_Sigma^{1/2}).
QSVT phases are fitted here (Dong, Lin and Lin symmetric initialization and least squares), so pyqsp is
not needed.
"""
import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate, UCRYGate, DiagonalGate, XGate
from qiskit.quantum_info import Operator
from scipy.optimize import least_squares

from .fem import ehat
from .readout import sigma_tilde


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


def wx_poly(phi, x):
    """<0| e^{i phi0 Z} prod_k W(x) e^{i phi_k Z} |0>, W = [[x, i s],[i s, x]], vectorized over x."""
    x = np.asarray(x, float); s = np.sqrt(1 - x * x)
    a = np.ones_like(x, complex); b = np.zeros_like(x, complex)          # row vector <0| * ...
    a, b = a * np.exp(1j * phi[0]), b * np.exp(-1j * phi[0])
    for p in phi[1:]:
        a, b = a * x + b * 1j * s, a * 1j * s + b * x
        a, b = a * np.exp(1j * p), b * np.exp(-1j * p)
    return a                                                             # <0|U|0>


def refl_poly(ph, x):
    """Re-convention polynomial <0| prod_j e^{i ph Z} R ... |0> with factors applied right-to-left as listed:
    U = e^{i ph[0] Z} R e^{i ph[1] Z} R ... e^{i ph[d-1] Z} R ; returns <0|U|0>."""
    x = np.asarray(x, float); s = np.sqrt(1 - x * x)
    a = np.ones_like(x, complex); b = np.zeros_like(x, complex)
    for p in ph:
        a, b = a * np.exp(1j * p), b * np.exp(-1j * p)
        a, b = a * x + b * s, a * s - b * x
    return a


def find_phases(f, d, nodes=None):
    """Symmetric W_x phases (length d+1) with Re P = f, then reflection phases (length d) fitted from them."""
    assert d % 2 == 0
    if nodes is None:
        k = np.arange(1, 2 * d + 2); nodes = np.cos(k * np.pi / (2 * (2 * d + 1)))
        nodes = nodes[nodes > 0]
    tgt = f(nodes); half = d // 2 + 1
    def full(h): return np.concatenate([h, h[-2::-1]]) if d % 2 == 0 else None
    h0 = np.zeros(half); h0[0] = np.pi / 4
    r = least_squares(lambda h: wx_poly(full(h), nodes).real - tgt, h0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    phi = full(r.x)
    # reflection convention: fit directly, initialised from the standard conversion
    ph0 = np.concatenate([[phi[0] + phi[-1]], phi[1:-1]]) - np.pi / 2
    ph0 = ph0[:d]
    xs = np.linspace(0, 1, 4 * d + 3)
    tgt_c = wx_poly(phi, xs)
    def res(ph):
        v = refl_poly(ph, xs) - tgt_c
        return np.concatenate([v.real, v.imag])
    best = None
    for shift in [0, np.pi / 2, np.pi, -np.pi / 2]:
        for flip in [1, -1]:
            g = flip * ph0.copy(); g[0] += shift
            rr = least_squares(lambda p: np.concatenate([(refl_poly(p, nodes).real - tgt)]), g,
                               xtol=1e-15, ftol=1e-15, gtol=1e-15)
            err = np.abs(refl_poly(rr.x, np.linspace(0, 1, 2001)).real - f(np.linspace(0, 1, 2001))).max()
            if best is None or err < best[0]: best = (err, rr.x)
    return best[1], best[0], phi


def filtered_value(V, chi, rho, f):
    """Target of the circuit: f(0) on the null space of H_s^T plus f(sigma_i) on each singular direction."""
    N2 = V.shape[1]; N = int(round(math.sqrt(N2)))
    St = sigma_tilde(chi, rho); Hs = np.sqrt(St)[:, None] * V; g = np.sqrt(St) * ehat(N)
    Um, sv, _ = np.linalg.svd(Hs, full_matrices=False)
    sv = np.minimum(sv, 1.0); cc = Um.T @ g
    ref = f(0.0) * (g @ g - cc @ cc) + np.sum(f(sv) * cc * cc)
    exact = g @ g - np.sum((cc * cc)[sv > 1e-8])
    sig_min = np.min(sv[sv > 1e-8])
    return ref, exact, sig_min


def build_seed_register_readout(V, oracle, w, rho, phases, n):
    """Readout with the seed register (w qubits, Hadamards on entry and exit) and the geometry oracle
    inside both copies of U_Sigma^{1/2}: R_chi = oracle, CZ on the output qubit, oracle.
    Qubits: loc, node, lH, lP, q, re, lP2, seed r (w), flag, output y. Only one randomized level (c = L)."""
    h = n // 2
    lH, lP, q, re, lP2 = 4 + n, 5 + n, 6 + n, 7 + n, 8 + n
    r = list(range(9 + n, 9 + n + w)); fq, yq = 9 + n + w, 10 + n + w; nq = 11 + n + w
    node = list(range(4, 4 + n)); loc = [0, 1, 2, 3]
    orc_q = node[h:] + node[:h] + r + [fq, yq]                  # oracle order: i, j, r, f, y

    def US(lcu):
        g0 = (1 + rho ** -0.5) / 2; th = 2 * math.acos(math.sqrt(g0))
        qc = QuantumCircuit(nq); qc.ry(th, lcu)
        qc.compose(oracle, orc_q, inplace=True); qc.cz(lcu, yq); qc.compose(oracle, orc_q, inplace=True)
        qc.ry(-th, lcu); return qc

    UV = build_UV(V, n)
    UH = QuantumCircuit(nq); UH.compose(UV, loc + node, inplace=True); UH.compose(US(lH), inplace=True)
    UHd = UH.inverse()
    qc = QuantumCircuit(nq)
    qc.h(r)                                                     # all 2^w seeds
    qc.h(node); qc.h([1, 2])                                    # e_hat
    qc.compose(US(lP), inplace=True)
    qc.h(re)
    Pi_in, Pi_out = loc + [lH], [3, lH]
    deg = len(phases)
    for m in range(deg):
        if m % 2 == 0: qc.compose(UHd, inplace=True); proj_phase(qc, phases[deg - 1 - m], Pi_in, q, re)
        else:          qc.compose(UH, inplace=True);  proj_phase(qc, phases[deg - 1 - m], Pi_out, q, re)
    qc.h(re)
    qc.compose(US(lP2).inverse(), inplace=True)
    qc.h([1, 2]); qc.h(node); qc.h(r)
    return qc
