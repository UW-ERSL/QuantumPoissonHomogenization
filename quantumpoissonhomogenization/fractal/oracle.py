"""oracle -- the geometry oracle U_chi of Section 3.5 as a Qiskit circuit of X, CX and CCX gates.

    U_chi |i>|j>|s>|f>|y> = |i>|j>|s>|0>|y xor chi_s(i,j)>

Registers: row index i and column index j (n = log2 N qubits each, least significant bit first), the
w-qubit state register r, which holds the seed s on input and on output, one flag qubit per randomized
level, and the output y.

    geometry_oracle(N, L, c)     the oracle with the 32-bit hash of the paper (hashing.P, hashing.T)
    SmallHash(W=4)               the same construction with the hash scaled down to W bits (Section 6.3)
    run_basis(qc, bits)          follow one computational basis state through a reversible circuit
"""
from qiskit import QuantumCircuit, QuantumRegister

from .hashing import W, H, ROUNDS, K, rot, gamma, level_constant


def _xor_const(qc, reg, k):
    for b in range(len(reg)):
        if (k >> b) & 1:
            qc.x(reg[b])


def _P(qc, r):
    """P in place on the 32-qubit register r; bit q of the integer state is qubit r[q]."""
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
        lo, hi = a, b                                  # swap halves by relabeling
        bits = lo + hi
        for q in range(W - 15):                        # s ^= s >> 15, ascending
            qc.cx(r[bits[q + 15]], r[bits[q]])
        for q in reversed(range(9, W)):                # s ^= s << 9, descending
            qc.cx(r[bits[q - 9]], r[bits[q]])
    return bits


def _level(qc, ir, jr, r, l, n):
    """r <- P(r xor T(d_l) xor C_l); the digit d_l is read from the index registers."""
    dbits = [jr[n - 2 * l], jr[n - 2 * l + 1], ir[n - 2 * l], ir[n - 2 * l + 1]]
    for b, q in enumerate(dbits):
        kb = rot(K, 7 * b, W)
        for k in range(W):
            if (kb >> k) & 1:
                qc.cx(q, r[k])
    _xor_const(qc, r, level_constant(l))
    assert _P(qc, r) == list(range(W))                 # after 4 rounds the labeling is the identity


def _flag(qc, r, f):                                   # f ^= (top two bits of r are zero)
    qc.x(r[W - 1]); qc.x(r[W - 2])
    qc.ccx(r[W - 1], r[W - 2], f)
    qc.x(r[W - 1]); qc.x(r[W - 2])


def geometry_oracle(N, L, c):
    n = N.bit_length() - 1
    ir, jr = QuantumRegister(n, "i"), QuantumRegister(n, "j")
    r, f, y = QuantumRegister(W, "r"), QuantumRegister(L - c + 1, "f"), QuantumRegister(1, "y")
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


def basis_input(i, j, s, n, w, flags):
    """Input bits of the oracle for element (i, j) and seed s, flags and output zero."""
    return ([(i >> b) & 1 for b in range(n)] + [(j >> b) & 1 for b in range(n)]
            + [(s >> b) & 1 for b in range(w)] + [0] * flags + [0])


# ----- the hash scaled down to W bits ---------------------------------------------
def _srot(x, r, w):
    r %= w
    return ((x << r) | (x >> (w - r))) & ((1 << w) - 1) if r else x


class SmallHash:
    """The hash of the paper with a W-bit state: Feistel halves of W/2 bits, xorshift s ^= s >> W/2,
    s ^= s << 1, and a W-bit spread constant. With W = 4 all 16 seeds fit in the circuit of Section 6.3."""

    def __init__(self, W=4, K=0b1011):
        self.W, self.H, self.K = W, W // 2, K
        self.sr, self.sl = W // 2, 1

    def gamma(self, t):
        return ((0x9E3779B9 * t) ^ 0x7F4A7C15) & ((1 << self.H) - 1)

    def C(self, l):
        return (0x9E3779B9 * l) & ((1 << self.W) - 1)

    def f(self, a):
        Hh = self.H
        return ((_srot(a, 1, Hh) & _srot(a, 8, Hh)) & ((1 << min(8, Hh)) - 1)) ^ _srot(a, 2, Hh)

    def P(self, s):
        Wd, Hh = self.W, self.H; m = (1 << Wd) - 1
        for t in range(1, ROUNDS + 1):
            a, b = s >> Hh, s & ((1 << Hh) - 1)
            a, b = b ^ self.f(a) ^ self.gamma(t), a
            s = (a << Hh) | b
            s ^= s >> self.sr
            s ^= (s << self.sl) & m
        return s

    def T(self, d):
        out = 0
        for b in range(4):
            if (d >> b) & 1:
                out ^= _srot(self.K, b, self.W)
        return out

    def chi(self, i, j, s, N, L, c):
        n = N.bit_length() - 1; r, inc = s, False
        for l in range(1, L + 1):
            d = ((i >> (n - 2 * l)) & 3) * 4 + ((j >> (n - 2 * l)) & 3)
            r = self.P(r ^ self.T(d) ^ self.C(l))
            if l >= c and r >> (self.W - 2) == 0:
                inc = True
        return inc

    def _P(self, qc, r):
        Wd, Hh = self.W, self.H
        lo, hi = list(range(Hh)), list(range(Hh, Wd))
        for t in range(1, ROUNDS + 1):
            a, b = hi, lo
            for k in range(Hh):
                if k < 8:
                    qc.ccx(r[a[(k - 1) % Hh]], r[a[(k - 8) % Hh]], r[b[k]])
                qc.cx(r[a[(k - 2) % Hh]], r[b[k]])
            for k in range(Hh):
                if (self.gamma(t) >> k) & 1:
                    qc.x(r[b[k]])
            lo, hi = a, b
            bits = lo + hi
            for q in range(Wd - self.sr):
                qc.cx(r[bits[q + self.sr]], r[bits[q]])
            for q in reversed(range(self.sl, Wd)):
                qc.cx(r[bits[q - self.sl]], r[bits[q]])
        return bits

    def _level(self, qc, ir, jr, r, l, n):
        dbits = [jr[n - 2 * l], jr[n - 2 * l + 1], ir[n - 2 * l], ir[n - 2 * l + 1]]
        for b, q in enumerate(dbits):
            kb = _srot(self.K, b, self.W)
            for k in range(self.W):
                if (kb >> k) & 1:
                    qc.cx(q, r[k])
        _xor_const(qc, r, self.C(l))
        assert self._P(qc, r) == list(range(self.W))

    def oracle(self, N, L, c):
        """U_chi with qubit order i (n), j (n), r (W), f, y."""
        n = N.bit_length() - 1; Wd = self.W
        ir, jr = QuantumRegister(n, "i"), QuantumRegister(n, "j")
        r, f, y = QuantumRegister(Wd, "r"), QuantumRegister(L - c + 1, "f"), QuantumRegister(1, "y")
        fwd = QuantumCircuit(ir, jr, r, f, y)
        for l in range(1, L + 1):
            self._level(fwd, ir, jr, r, l, n)
            if l >= c:
                fwd.x(r[Wd - 1]); fwd.x(r[Wd - 2]); fwd.ccx(r[Wd - 1], r[Wd - 2], f[l - c])
                fwd.x(r[Wd - 1]); fwd.x(r[Wd - 2])
        qc = fwd.copy()
        qc.x(f); qc.mcx(list(f), y[0]); qc.x(f); qc.x(y[0])
        qc.compose(fwd.inverse(), inplace=True)
        return qc
