"""Appendix A: specification of the hash and a traced example.
Re-implements the permutation P and the digit spread T in plain Python integers, asserts that they agree
with fractal/oracle/cheap/perms.feistel_mix(R=4, inject='spread', ands_per_round=8) and harness.carpet,
and prints the trace of elements (1,6) and (1,7) for one seed at L = 2, c = 2."""
import sys

import numpy as np
import perms; from harness import carpet

W, H = 32, 16
M32, M16 = (1 << 32) - 1, (1 << 16) - 1
K = 0x8E3A5C71                                       # spread constant of T
def rot(x, r, w): return ((x << r) | (x >> (w - r))) & ((1 << w) - 1)
def gamma(t): return ((0x9E3779B9 * t) ^ 0x7F4A7C15) & M16      # round constant, t = 1..4
def C(l): return (0x9E3779B9 * l) & M32                          # level constant, l = 1..L
def T(d): return np.bitwise_xor.reduce([rot(K, 7 * b, W) for b in range(4) if (d >> b) & 1] or [0])
def f(a): return ((rot(a, 1, H) & rot(a, 8, H)) & 0xFF) ^ rot(a, 2, H)   # Simon f, AND terms kept on bits 0-7
def P(s):
    for t in range(1, 5):
        a, b = s >> H, s & M16
        a, b = b ^ f(a) ^ gamma(t), a
        s = (a << H) | b
        s ^= s >> 15; s ^= (s << 9) & M32
    return s

Pref, w, _, inj = perms.feistel_mix(R=4, inject='spread', ands_per_round=8)
rng = np.random.default_rng(0)
for s in rng.integers(0, 1 << 32, 1000, dtype=np.uint64):
    assert P(int(s)) == int(Pref(np.array([s]))[0])
for d in range(16):
    assert int(T(d)) == int(inj(np.array([d], dtype=np.uint64))[0])

print("Specification")
print("  K = 0x%08X, T(d) = XOR over set bits b of d of (K <<< 7b)" % K)
for b in range(4): print("    T(2^%d) = 0x%08X" % (b, rot(K, 7 * b, W)))
print("  C_l = 0x9E3779B9 * l mod 2^32:", ", ".join("C_%d = 0x%08X" % (l, C(l)) for l in range(1, 5)))
print("  gamma_t = (0x9E3779B9 t) xor 0x7F4A7C15 mod 2^16:", ", ".join("gamma_%d = 0x%04X" % (t, gamma(t)) for t in range(1, 5)))

def chi_of(seed, ix, iy, L=2, c=2):
    r = seed; chi = 0
    for l in range(1, L + 1):
        d = 4 * ((ix >> (2 * (L - l))) & 3) + ((iy >> (2 * (L - l))) & 3)
        r = P(r ^ int(T(d)) ^ C(l))
        if l >= c: chi |= int((r >> 30) == 0)
    return chi
seeds = np.random.default_rng([1, 99]).integers(0, 1 << 32, 100)
seed = next(int(s) for s in seeds if chi_of(int(s), 1, 6) == 0 and chi_of(int(s), 1, 7) == 1)  # first seed where the siblings differ
L, c, N = 2, 2, 16
print("\nTrace, seed s = 0x%08X, L = %d, c = %d" % (seed, L, c))
chi_ref = carpet(Pref, w, N, L, seed, c, inj)
for (ix, iy) in [(1, 6), (1, 7)]:
    r = seed; chi = 0
    print("element (%d,%d)" % (ix, iy))
    for l in range(1, L + 1):
        a_l = (ix >> (2 * (L - l))) & 3; b_l = (iy >> (2 * (L - l))) & 3; d = 4 * a_l + b_l
        x = r ^ int(T(d)) ^ C(l); r = P(x); xi = int((r >> 30) == 0)
        if l >= c: chi |= xi
        print("  l=%d: (a,b)=(%d,%d) d=%2d  T(d)=0x%08X  input to P=0x%08X  r_l=0x%08X  top2=%d%d  xi=%d"
              % (l, a_l, b_l, d, int(T(d)), x, r, r >> 31, (r >> 30) & 1, xi))
    print("  chi =", chi); assert chi == int(chi_ref[ix, iy])

x6 = C(2) ^ int(T(6)); x7 = C(2) ^ int(T(7))
print("\nLevel-2 inputs of the two elements differ in %d bits with T, and in %d bit with low-bit injection"
      % (bin(x6 ^ x7).count('1'), bin(6 ^ 7).count('1')))
