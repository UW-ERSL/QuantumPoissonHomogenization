"""Geometry oracle U_chi of Section 3.5 as a Qiskit circuit, and the classical carpet it must reproduce.

    U_chi |i>|j>|s>|f>|y> = |i>|j>|s>|0>|y xor chi_s(i,j)>

Registers: row index i and column index j (n = log2 N qubits each), seed / state register r (w = 32 qubits,
holds s on entry and on exit), one flag qubit per randomized level, output y. Gates: X, CX, CCX only.
The hash is the one of Appendix A: r <- P(r xor T(d_l) xor C_l), P = 4 Feistel rounds with the Simon
round function (AND terms on bits 0-7) and an xorshift layer; the choice at level l >= c is
'inclusion' when the two top bits of r_l are zero (p = 1/4)."""
from qiskit import QuantumCircuit, QuantumRegister

W, H, ROUNDS = 32, 16, 4
K = 0x8E3A5C71                                         # spread constant of T


def rot(x, r, w):
    return ((x << r) | (x >> (w - r))) & ((1 << w) - 1)


def gamma(t):                                          # Feistel round constant, t = 1..4
    return ((0x9E3779B9 * t) ^ 0x7F4A7C15) & ((1 << H) - 1)


def level_constant(l):                                 # C_l
    return (0x9E3779B9 * l) & ((1 << W) - 1)


# ----- classical reference --------------------------------------------------
def P(s):
    for t in range(1, ROUNDS + 1):
        a, b = s >> H, s & ((1 << H) - 1)
        f = ((rot(a, 1, H) & rot(a, 8, H)) & 0xFF) ^ rot(a, 2, H)
        a, b = b ^ f ^ gamma(t), a
        s = (a << H) | b
        s ^= s >> 15
        s ^= (s << 9) & ((1 << W) - 1)
    return s


def T(d):
    out = 0
    for b in range(4):
        if (d >> b) & 1:
            out ^= rot(K, 7 * b, W)
    return out


def chi(i, j, s, N, L, c):
    n = N.bit_length() - 1
    r, inc = s, False
    for l in range(1, L + 1):
        d = ((i >> (n - 2 * l)) & 3) * 4 + ((j >> (n - 2 * l)) & 3)
        r = P(r ^ T(d) ^ level_constant(l))
        if l >= c and r >> (W - 2) == 0:
            inc = True
    return inc


# ----- quantum circuit --------------------------------------------------------
def _xor_const(qc, reg, k):
    for b in range(len(reg)):
        if (k >> b) & 1:
            qc.x(reg[b])


def _P(qc, r):
    """In place on the 32-qubit register r; bit q of the integer state is qubit r[q]."""
    lo, hi = list(range(H)), list(range(H, W))         # b = low half, a = high half (relabeled each round)
    for t in range(1, ROUNDS + 1):
        a, b = hi, lo
        for k in range(H):                             # b ^= f(a): AND terms on bits 0-7, then a <<< 2
            if k < 8:
                qc.ccx(r[a[(k - 1) % H]], r[a[(k - 8) % H]], r[b[k]])
            qc.cx(r[a[(k - 2) % H]], r[b[k]])
        for k in range(H):                             # b ^= gamma_t
            if (gamma(t) >> k) & 1:
                qc.x(r[b[k]])
        lo, hi = a, b                                  # swap halves: (a, b) -> (b ^ f(a) ^ gamma, a)
        bits = lo + hi                                 # integer bit q lives on qubit r[bits[q]]
        for q in range(W - 15):                        # s ^= s >> 15, ascending
            qc.cx(r[bits[q + 15]], r[bits[q]])
        for q in reversed(range(9, W)):                # s ^= s << 9, descending
            qc.cx(r[bits[q - 9]], r[bits[q]])
        r_bits = bits
    return r_bits                                      # final labeling (always the identity, checked below)


def _level(qc, ir, jr, r, l, n):
    """r <- P(r xor T(d_l) xor C_l); the digit d_l is read from the index registers."""
    dbits = [jr[n - 2 * l], jr[n - 2 * l + 1], ir[n - 2 * l], ir[n - 2 * l + 1]]
    for b, q in enumerate(dbits):
        kb = rot(K, 7 * b, W)
        for k in range(W):
            if (kb >> k) & 1:
                qc.cx(q, r[k])
    _xor_const(qc, r, level_constant(l))
    assert _P(qc, r) == list(range(W))


def _flag(qc, r, f):                                   # f ^= (top two bits of r are zero)
    qc.x(r[W - 1]); qc.x(r[W - 2])
    qc.ccx(r[W - 1], r[W - 2], f)
    qc.x(r[W - 1]); qc.x(r[W - 2])


def geometry_oracle(N, L, c):
    n = N.bit_length() - 1
    ir, jr = QuantumRegister(n, 'i'), QuantumRegister(n, 'j')
    r, f, y = QuantumRegister(W, 'r'), QuantumRegister(L - c + 1, 'f'), QuantumRegister(1, 'y')
    fwd = QuantumCircuit(ir, jr, r, f, y)
    for l in range(1, L + 1):
        _level(fwd, ir, jr, r, l, n)
        if l >= c:
            _flag(fwd, r, f[l - c])
    qc = fwd.copy()
    qc.x(f); qc.mcx(list(f), y[0]); qc.x(f); qc.x(y[0])  # y ^= OR(flags)
    qc.compose(fwd.inverse(), inplace=True)
    return qc


def run_basis(qc, bits):
    """Apply a circuit of X, CX, CCX, MCX gates to a computational basis state (list of 0/1)."""
    bits = list(bits)
    for inst in qc.data:
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if all(bits[q] for q in qs[:-1]):
            bits[qs[-1]] ^= 1
    return bits
