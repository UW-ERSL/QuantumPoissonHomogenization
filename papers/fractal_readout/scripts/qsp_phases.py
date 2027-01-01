"""QSVT phases (reflection convention) for an even real target f on [0,1]:
Re <0| prod_j [e^{i phi_{2j-1} Z} R(x) e^{i phi_{2j} Z} R(x)] |0> = f(x), R(x) = [[x, s],[s, -x]], s = sqrt(1-x^2).
Phases are found in the W_x convention (Dong-Lin-Lin symmetric init + least squares) and converted."""
import numpy as np
from scipy.optimize import least_squares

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

if __name__ == '__main__':
    import sys; 
    import math
    rho, eps_p, delta = 10.0, 1e-2 / 3, 1e-3
    a = rho ** -0.5; t = math.ceil(0.5 * math.sqrt(rho) * math.log(2 / eps_p)); z0 = (1 + a * a) / (1 - a * a)
    def T(z):
        z = np.asarray(z, float)
        return np.where(np.abs(z) <= 1, np.cos(t * np.arccos(np.clip(z, -1, 1))), np.sign(z) ** t * np.cosh(t * np.arccosh(np.maximum(np.abs(z), 1))))
    f = lambda x: (1 - delta) * T((1 + a * a - 2 * np.asarray(x) ** 2) / (1 - a * a)) / T(z0)
    ph, err, phi = find_phases(f, 2 * t)
    print("degree", 2 * t, "max |Re P - f| (refl):", err, " wx:", np.abs(wx_poly(phi, np.linspace(0,1,2001)).real - f(np.linspace(0,1,2001))).max())
