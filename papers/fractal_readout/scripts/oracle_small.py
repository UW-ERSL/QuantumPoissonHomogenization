"""Geometry oracle of Section 3.5 with the hash scaled down to a w-qubit state register (w = 4 for Section 7).

The structure is that of oracle.py: r <- P(r xor T(d_l) xor C_l) at every level, P = 4 Feistel rounds with the
Simon round function and an xorshift layer, inclusion at level l >= c when the two top bits of r_l are zero.
Only the widths change: halves of w/2 bits, xorshift s ^= s >> w/2, s ^= s << 1, and a 4-bit spread constant."""
from qiskit import QuantumCircuit, QuantumRegister

ROUNDS = 4


def rot(x, r, w):
    r %= w
    return ((x << r) | (x >> (w - r))) & ((1 << w) - 1) if r else x


class SmallHash:
    def __init__(self, W=4, K=0b1011):
        self.W, self.H, self.K = W, W // 2, K
        self.sr, self.sl = W // 2, 1                    # xorshift amounts

    def gamma(self, t):
        return ((0x9E3779B9 * t) ^ 0x7F4A7C15) & ((1 << self.H) - 1)

    def C(self, l):
        return (0x9E3779B9 * l) & ((1 << self.W) - 1)

    def f(self, a):
        H = self.H
        return ((rot(a, 1, H) & rot(a, 8, H)) & ((1 << min(8, H)) - 1)) ^ rot(a, 2, H)

    def P(self, s):
        W, H = self.W, self.H; m = (1 << W) - 1
        for t in range(1, ROUNDS + 1):
            a, b = s >> H, s & ((1 << H) - 1)
            a, b = b ^ self.f(a) ^ self.gamma(t), a
            s = (a << H) | b
            s ^= s >> self.sr
            s ^= (s << self.sl) & m
        return s

    def T(self, d):
        out = 0
        for b in range(4):
            if (d >> b) & 1:
                out ^= rot(self.K, b, self.W)
        return out

    def chi(self, i, j, s, N, L, c):
        n = N.bit_length() - 1; r, inc = s, False
        for l in range(1, L + 1):
            d = ((i >> (n - 2 * l)) & 3) * 4 + ((j >> (n - 2 * l)) & 3)
            r = self.P(r ^ self.T(d) ^ self.C(l))
            if l >= c and r >> (self.W - 2) == 0:
                inc = True
        return inc

    # ----- circuit ---------------------------------------------------------------
    def _P(self, qc, r):
        W, H = self.W, self.H
        lo, hi = list(range(H)), list(range(H, W))
        for t in range(1, ROUNDS + 1):
            a, b = hi, lo
            for k in range(H):                          # b ^= f(a)
                if k < 8:
                    qc.ccx(r[a[(k - 1) % H]], r[a[(k - 8) % H]], r[b[k]])
                qc.cx(r[a[(k - 2) % H]], r[b[k]])
            for k in range(H):
                if (self.gamma(t) >> k) & 1:
                    qc.x(r[b[k]])
            lo, hi = a, b
            bits = lo + hi
            for q in range(W - self.sr):                 # s ^= s >> sr
                qc.cx(r[bits[q + self.sr]], r[bits[q]])
            for q in reversed(range(self.sl, W)):        # s ^= s << sl
                qc.cx(r[bits[q - self.sl]], r[bits[q]])
        return bits

    def _level(self, qc, ir, jr, r, l, n):
        dbits = [jr[n - 2 * l], jr[n - 2 * l + 1], ir[n - 2 * l], ir[n - 2 * l + 1]]
        for b, q in enumerate(dbits):
            kb = rot(self.K, b, self.W)
            for k in range(self.W):
                if (kb >> k) & 1:
                    qc.cx(q, r[k])
        for k in range(self.W):
            if (self.C(l) >> k) & 1:
                qc.x(r[k])
        assert self._P(qc, r) == list(range(self.W))

    def oracle(self, N, L, c):
        """U_chi |i>|j>|s>|f>|y> = |i>|j>|s>|0>|y xor chi_s(i,j)>; qubit order i (n), j (n), r (W), f, y."""
        n = N.bit_length() - 1; W = self.W
        ir, jr = QuantumRegister(n, 'i'), QuantumRegister(n, 'j')
        r, f, y = QuantumRegister(W, 'r'), QuantumRegister(L - c + 1, 'f'), QuantumRegister(1, 'y')
        fwd = QuantumCircuit(ir, jr, r, f, y)
        for l in range(1, L + 1):
            self._level(fwd, ir, jr, r, l, n)
            if l >= c:
                fwd.x(r[W - 1]); fwd.x(r[W - 2]); fwd.ccx(r[W - 1], r[W - 2], f[l - c]); fwd.x(r[W - 1]); fwd.x(r[W - 2])
        qc = fwd.copy()
        qc.x(f); qc.mcx(list(f), y[0]); qc.x(f); qc.x(y[0])
        qc.compose(fwd.inverse(), inplace=True)
        return qc
