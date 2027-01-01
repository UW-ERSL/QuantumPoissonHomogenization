"""hashing -- the random carpet and the reversible hash that generates it (Section 3 and Appendix A).

The realization with seed s has an inclusion in element (i, j) when, for some level l >= c, the state
r_l = P(r_{l-1} xor T(d_l) xor C_l), r_0 = s, has its two top bits equal to zero (p = 1/4); d_l is the
base-4 digit pair of (i, j) at level l. Two forms of P are here:

    spec: rot, gamma, level_constant, P, T, chi      plain Python integers, one element at a time
    vectorized: feistel, feistel_mix, carpet          numpy uint64 arrays, a whole grid at once

HASH is the permutation of the paper (4 Feistel rounds, 8 AND terms per round, xorshift mixing, digit
spread T); random_carpet(N, L, seed, c) draws one realization with it. iid(N, L, p, k, c) draws the
reference with independent choices at every level.
"""
import numpy as np

U = np.uint64
W, H, ROUNDS = 32, 16, 4
K = 0x8E3A5C71                                           # spread constant of T


# ----- specification, plain integers -------------------------------------------
def rot(x, r, w):
    return ((x << r) | (x >> (w - r))) & ((1 << w) - 1)


def gamma(t):                                            # Feistel round constant, t = 1..4
    return ((0x9E3779B9 * t) ^ 0x7F4A7C15) & ((1 << H) - 1)


def level_constant(l):                                   # C_l
    return (0x9E3779B9 * l) & ((1 << W) - 1)


def f_round(a):                                          # Simon round function, AND terms on bits 0-7
    return ((rot(a, 1, H) & rot(a, 8, H)) & 0xFF) ^ rot(a, 2, H)


def P(s):
    for t in range(1, ROUNDS + 1):
        a, b = s >> H, s & ((1 << H) - 1)
        a, b = b ^ f_round(a) ^ gamma(t), a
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
    """Inclusion indicator of element (i, j) for seed s on an N x N grid, N = 4^L, randomized from level c."""
    n = N.bit_length() - 1
    r, inc = s, False
    for l in range(1, L + 1):
        d = ((i >> (n - 2 * l)) & 3) * 4 + ((j >> (n - 2 * l)) & 3)
        r = P(r ^ T(d) ^ level_constant(l))
        if l >= c and r >> (W - 2) == 0:
            inc = True
    return inc


# ----- vectorized candidates (Table 2) -------------------------------------------
def _rot(x, r, w):
    m = U((1 << w) - 1)
    return ((x << U(r)) | (x >> U(w - r))) & m


def _k(r, w):
    return U((0x9e3779b9 * (r + 1) ^ 0x7f4a7c15) & ((1 << w) - 1))


def feistel(w=32, R=10):
    """Simon-style balanced Feistel without mixing: (a, b) -> (b ^ f(a) ^ k_r, a). Returns (P, w, ANDs)."""
    h = w // 2; hm = U((1 << h) - 1); r1, r2, r3 = (1, 8, 2)

    def Pv(s):
        a, b = s >> U(h), s & hm
        for r in range(R):
            a, b = b ^ (_rot(a, r1, h) & _rot(a, r2, h)) ^ _rot(a, r3, h) ^ _k(r, h), a
        return (a << U(h)) | b
    return Pv, w, R * h, (lambda d: d)


def _spread(d, w, Kc=K):
    """GF(2)-linear spread of the 4 digit bits over the word: XOR of (K <<< 7b) for each set bit b."""
    m = U((1 << w) - 1); out = np.zeros_like(d)
    for b in range(4):
        out ^= np.where((d >> U(b)) & U(1), U(((Kc << (7 * b)) | (Kc >> (w - 7 * b))) & ((1 << w) - 1)), U(0))
    return out & m


def feistel_mix(R=4, ands_per_round=8, w=32):
    """Feistel rounds with a CNOT-only xorshift layer after each round and the digit spread T.
    Returns (P, w, ANDs per application, injection of the digits)."""
    h = w // 2; hm = U((1 << h) - 1); m = U((1 << w) - 1); r1, r2, r3 = (1, 8, 2)
    amask = U((1 << ands_per_round) - 1)

    def Pv(s):
        for r in range(R):
            a, b = s >> U(h), s & hm
            a, b = b ^ ((_rot(a, r1, h) & _rot(a, r2, h)) & amask) ^ _rot(a, r3, h) ^ _k(r, h), a
            s = (a << U(h)) | b
            s ^= s >> U(15); s ^= (s << U(9)) & m; s &= m
        return s
    return Pv, w, R * ands_per_round, (lambda d: _spread(d, w))


HASH = feistel_mix(R=4, ands_per_round=8)


def carpet(N, L, seed, c=2, perm=HASH):
    """Inclusion indicator on the whole N x N grid (first index i), hashed with perm = (P, w, ANDs, inj)."""
    Pv, w, _, inj = perm
    n = int(np.log2(N)); i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij"); m = (1 << w) - 1
    s = np.full((N, N), seed & m, dtype=np.uint64); h = np.zeros((N, N), bool)
    for l in range(1, L + 1):
        d = (((i >> (n - 2 * l)) & 3) * 4 + ((j >> (n - 2 * l)) & 3)).astype(np.uint64)
        s = Pv(s ^ inj(d) ^ U((0x9e3779b9 * l) & m))
        if l >= c:
            h |= (s >> U(w - 2)) == 0
    return h


random_carpet = carpet


def iid(N, L, p, k, c=1):
    """Reference realization k with independent choices (probability p) for every square at levels c..L."""
    rng = np.random.default_rng(10 ** 6 + k); n = int(np.log2(N))
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij"); h = np.zeros((N, N), bool)
    for l in range(c, L + 1):
        B = rng.random((4 ** l, 4 ** l)) < p; h |= B[i >> (n - 2 * l), j >> (n - 2 * l)]
    return h


def deterministic_carpet(L):
    """Base-4 carpet with the central 2 x 2 block of every square removed at every level."""
    N = 4 ** L; n = 2 * L; i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    h = np.zeros((N, N), bool)
    for l in range(1, L + 1):
        a = (i >> (n - 2 * l)) & 3; b = (j >> (n - 2 * l)) & 3; h |= np.isin(a, (1, 2)) & np.isin(b, (1, 2))
    return h


def paper_seeds(count, key=(5, 5)):
    """The uniform 32-bit seeds used in Sections 5 to 7 (default key) or elsewhere (other keys)."""
    return [int(s) for s in np.random.default_rng(list(key)).integers(0, 1 << 32, count)]
