"""Candidate cheap reversible permutations P on a w-bit state, vectorized over numpy uint64 arrays.
Each returns (P, w, toffolis_per_call_compute_only)."""
import numpy as np
U = np.uint64
def _rot(x, r, w): m = U((1 << w) - 1); return ((x << U(r)) | (x >> U(w - r))) & m
def _k(r, w): return U((0x9e3779b9 * (r + 1) ^ 0x7f4a7c15) & ((1 << w) - 1))

def feistel(w=32, R=10, rots=None):
    """Simon-style balanced Feistel: (a,b) -> (b ^ f(a) ^ k_r, a), f(a) = (a<<<r1 & a<<<r2) ^ a<<<r3. w/2 Toffolis per round."""
    h = w // 2; hm = U((1 << h) - 1); r1, r2, r3 = rots or ((1, 8, 2) if h == 16 else (1, 5, 2) if h == 8 else (1, 7, 2))
    def P(s):
        a, b = s >> U(h), s & hm
        for r in range(R):
            a, b = b ^ (_rot(a, r1, h) & _rot(a, r2, h)) ^ _rot(a, r3, h) ^ _k(r, h), a
        return (a << U(h)) | b
    return P, w, R * h

def nlfsr(w=32, k=64, taps=(7, 13, 21, 3), ands=1):
    """Fibonacci NLFSR clocked k times: fb = s0 ^ s_a ^ (s_b & s_c) [^ (s_d & s_e)]; shift right, fb into the top bit.
    s0 enters linearly, so each clock is invertible and done in place (fb written onto s0, then relabel). ands Toffolis per clock."""
    a, b, c, d = taps; m = U((1 << w) - 1)
    def bit(s, i): return (s >> U(i)) & U(1)
    def P(s):
        for t in range(k):
            fb = bit(s, 0) ^ bit(s, a) ^ (bit(s, b) & bit(s, c)) ^ U(t & 1)
            if ands == 2: fb ^= bit(s, d) & bit(s, (d + 11) % w)
            s = (s >> U(1)) | (fb << U(w - 1))
        return s & m
    return P, w, k * ands

def chi_spn(w=31, R=4, rots=(1, 6, 15)):
    """Keccak-style round: chi on a ring of odd width w (a_i ^= ~a_{i+1} & a_{i+2}), then a linear mix
    x ^= x<<<r1 ^ x<<<r2 is NOT invertible in general, so use x ^= x<<<r (invertible for suitable r? no) -> use a bit
    permutation (rotation by r3) plus a constant: CNOT-free relabel. w Toffolis per round if chi done out of place."""
    m = U((1 << w) - 1)
    def P(s):
        for r in range(R):
            n1 = _rot(s, w - 1, w); n2 = _rot(s, w - 2, w)          # a_{i+1}, a_{i+2}
            s = s ^ ((~n1) & m & n2)
            s = _rot(s, rots[2], w) ^ ((s >> U(7)) & U(0x1FF)) ^ _k(r, w)   # invertible: xor of a right-shifted copy into low bits
            s &= m
        return s
    return P, w, R * w

def _expand(d, w, K=0x8E3A5C71):
    """GF(2)-linear spread of the 4 digit bits over the word: XOR of (K <<< 7b) for each set bit b (CNOTs only)."""
    m = U((1 << w) - 1); out = np.zeros_like(d)
    for b in range(4):
        out ^= np.where((d >> U(b)) & U(1), U(((K << (7 * b)) | (K >> (w - 7 * b))) & ((1 << w) - 1)), U(0))
    return out & m

def feistel_mix(w=32, R=4, inject='low', mix=True, ands_per_round=None):
    """Feistel rounds (w/2 ANDs each, or fewer) with an optional CNOT-only invertible xorshift layer after each round.
    inject: 'low' = digits XORed into bits 0-3; 'high' = into the half that feeds f first; 'spread' = GF(2)-linear spread."""
    h = w // 2; hm = U((1 << h) - 1); m = U((1 << w) - 1); r1, r2, r3 = (1, 8, 2)
    amask = U((1 << (ands_per_round or h)) - 1)
    def P(s):
        for r in range(R):
            a, b = s >> U(h), s & hm
            a, b = b ^ ((_rot(a, r1, h) & _rot(a, r2, h)) & amask) ^ _rot(a, r3, h) ^ _k(r, h), a
            s = (a << U(h)) | b
            if mix:
                s ^= s >> U(15); s ^= (s << U(9)) & m; s &= m
        return s
    inj = {'low': lambda d: d, 'high': lambda d: d << U(h), 'spread': lambda d: _expand(d, w)}[inject]
    return P, w, R * (ands_per_round or h), inj
