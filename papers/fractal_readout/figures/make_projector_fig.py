"""Figure fig:projector: (a) least-squares geometry of the projector readout, (b) Chebyshev filter Phi of
Equation (filter) for rho = 10 and 100, eps_p = 1e-2 (filter from scripts/check_lsq_readout.py)."""
import os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '../scripts')
import math, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def filter_poly(rho, eps_p):                      # same as scripts/check_lsq_readout.filter_poly
    a = rho ** -0.5; t = math.ceil(0.5 * math.sqrt(rho) * math.log(2 / eps_p))
    z0 = (1 + a * a) / (1 - a * a)
    def T(z):
        z = np.asarray(z, float)
        return np.where(np.abs(z) <= 1, np.cos(t * np.arccos(np.clip(z, -1, 1))),
                        np.sign(z) ** t * np.cosh(t * np.arccosh(np.maximum(np.abs(z), 1))))
    return (lambda x: T((1 + a * a - 2 * np.asarray(x) ** 2) / (1 - a * a)) / T(z0)), 2 * t

plt.rcParams.update({'font.size': 15, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
fig, (a, b) = plt.subplots(1, 2, figsize=(8.0, 3.6), gridspec_kw={'width_ratios': [1.1, 1]})

# (a) geometry: g, its projection onto range(H), and the residual
d = np.array([1.0, 0.35]); d /= np.linalg.norm(d); g = np.array([0.75, 0.95]); p = (g @ d) * d
a.plot([-0.25 * d[0], 1.25 * d[0]], [-0.25 * d[1], 1.25 * d[1]], color='0.5', lw=6, alpha=0.35, solid_capstyle='butt')
a.text(0.98, 0.2, r'range of $H$', ha='left', va='top', color='0.35')
a.annotate('', g, (0, 0), arrowprops=dict(arrowstyle='-|>', lw=1.6, color='k'))
a.annotate('', p, (0, 0), arrowprops=dict(arrowstyle='-|>', lw=1.6, color='#2166ac'))
a.plot([p[0], g[0]], [p[1], g[1]], '--', color='#b2182b', lw=1.6)
a.text(g[0] - 0.05, g[1] + 0.02, r'$g$', ha='right', va='bottom')
a.text(0.55, 0.04, r'$\Pi_H\, g$', ha='left', va='top', color='#2166ac')
m = (p + g) / 2
a.text(m[0] + 0.04, m[1], r'$(I-\Pi_H)\,g$', ha='left', va='center', color='#b2182b')
a.text(0.02, -0.32, r'$\min_x \|Hx-g\|^2 = \|(I-\Pi_H)\,g\|^2$', fontsize=14)
n = np.array([-d[1], d[0]]); r = 0.06
a.plot([p[0] - r * d[0], p[0] - r * d[0] + r * n[0], p[0] + r * n[0]], [p[1] - r * d[1], p[1] - r * d[1] + r * n[1], p[1] + r * n[1]], color='k', lw=0.9)
a.set_xlim(-0.15, 1.75); a.set_ylim(-0.45, 1.15); a.set_aspect('equal'); a.axis('off')
a.set_title('(a)', fontsize=15)

# (b) filter for two contrasts
x = np.linspace(0, 1, 4001); eps_p = 1e-2
for rho, col, ls in [(10, '#b2182b', '-'), (100, '#2166ac', '--')]:
    f, deg = filter_poly(rho, eps_p)
    b.plot(x, f(x), ls, color=col, lw=1.6, label=rf'$\rho = {rho}$, degree ${deg}$')
    b.axvline(rho ** -0.5, color=col, lw=0.8, ls=':')
b.axhspan(-eps_p, eps_p, color='0.85', zorder=0)
b.text(0.98, 0.06, r'$|\Phi| \leq \varepsilon_{\mathrm{p}}$', ha='right', va='bottom', fontsize=14)
b.set_xlabel(r'singular value $\sigma$ of $H_s$'); b.set_ylabel(r'$\Phi(\sigma)$')
b.set_xlim(0, 1); b.set_ylim(-0.1, 1.05); b.set_yticks([0, 0.5, 1]); b.set_xticks([0, 0.5, 1]); b.legend(frameon=False, fontsize=14, loc='upper right')
b.set_title('(b)', fontsize=15)
fig.tight_layout(); fig.savefig('projector_filter.pdf')
for rho in (10, 100):
    f, deg = filter_poly(rho, eps_p); xs = np.linspace(rho ** -0.5, 1, 100001)
    print(rho, deg, float(np.abs(f(xs)).max()), float(f(0.0)))
