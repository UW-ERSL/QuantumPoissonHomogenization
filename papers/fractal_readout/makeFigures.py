"""makeFigures.py -- the data figures of the paper, written to figs/ as PDF (the carpet panels of Figure 2 as PNG).

    python makeFigures.py            every figure (about 20 seconds)
    python makeFigures.py circuit    just that one
    python makeFigures.py --list     names and destinations

figs/fractal_kinds.pdf         (fig:fractal-kinds, Sec. 1)   three kinds of fractal models of porous media
figs/carpet_seed{1,2,3}.png    (fig:pipeline, Sec. 1)        carpet panels of the pipeline figure
figs/carpet_deterministic.pdf  (fig:det-carpet, Sec. 3)      deterministic base-4 carpet, L = 1, 2, 3
figs/carpet_random.pdf         (fig:random-carpet, Sec. 3)   one random carpet, L = 2, 3, 4
figs/projector_filter.pdf      (fig:projector, Sec. 5.2)     least-squares geometry and the Chebyshev filter
figs/circuit_check.pdf         (fig:circuit, Sec. 6.3)       gate-level readout, 16 seeds, from results/circuit.csv
figs/crossover.pdf             (fig:crossover, Sec. 7)       classical and quantum run times against N

The TikZ figures (pipeline, oracle, block encoding, readout circuit) are part of the paper source.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))     # figs/ goes to this folder
import logging
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Polygon

from quantumpoissonhomogenization.fractal import (carpet, deterministic_carpet, filter_poly, quantum_toffoli,
                                                  classical_ops, T_OP, T_TOF)
from quantumpoissonhomogenization.reproduce import dispatch

logging.getLogger("fontTools").setLevel(logging.ERROR)   # harmless font-timestamp warnings when matplotlib
                                                        # subsets the Computer Modern fonts into the PDF
FIGDIR = "figs"
BLUE, BEIGE = "#2b6cb0", "#f2e8cf"                     # high and low permeability
CMAP = ListedColormap([BLUE, BEIGE])
SEED_FIG = int(np.random.default_rng([1, 99]).integers(0, 1 << 32))   # the seed of Figures 3 and 4


def save(fig, name):
    os.makedirs(FIGDIR, exist_ok=True); fig.savefig(f"{FIGDIR}/{name}"); plt.close(fig); print(f"    {FIGDIR}/{name}")


def serif():
    plt.rcdefaults(); plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "pdf.fonttype": 42})


# ---- fig:fractal-kinds (Sec. 1) -----------------------------------------------------------------
def fig_fractal_kinds():
    plt.rcdefaults()
    fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.7))
    for a in ax:
        a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    a = ax[0]; a.add_patch(Rectangle((0, 0), 1, 1, color=BEIGE))         # capillary bundle, N(>=r) ~ r^-1.5
    D, rmax = 1.5, 0.028; widths = []
    for k in range(3):
        widths += [2 * rmax * 2.0 ** -k] * int(round(2.0 ** (D * k)))
    np.random.default_rng(3).shuffle(widths)
    gap = (1 - sum(widths)) / (len(widths) + 1); y = gap
    for wdt in widths:
        a.add_patch(Rectangle((0, y), 1, wdt, color=BLUE)); y += wdt + gap
    a.set_title("(a) capillary bundle", fontsize=10)
    a = ax[1]; a.add_patch(Rectangle((0, 0), 1, 1, color=BEIGE))         # binary tree, Murray widths

    def branch(x, y, ang, length, width, level):
        if level == 0:
            return
        x2, y2 = x + length * np.cos(ang), y + length * np.sin(ang)
        nx, ny = -np.sin(ang) * width / 2, np.cos(ang) * width / 2
        a.add_patch(Polygon([(x + nx, y + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x - nx, y - ny)],
                            color=BLUE, lw=0))
        for s in (+1, -1):
            branch(x2, y2, ang + s * 0.6 / (1 + 0.15 * (6 - level)), length / np.sqrt(2), width * 2 ** (-1 / 3),
                   level - 1)
    branch(0.0, 0.5, 0.0, 0.30, 0.07, 6)
    a.set_title("(b) fractal tree network", fontsize=10)
    a = ax[2]; h = carpet(64, 3, SEED_FIG, 2)                              # random carpet of Sec. 3
    a.imshow(h.T, origin="lower", cmap=CMAP, extent=[0, 1, 0, 1], interpolation="nearest", vmin=0, vmax=1)
    for t in np.linspace(0, 1, 5):
        a.axhline(t, color="k", lw=0.5, alpha=.4); a.axvline(t, color="k", lw=0.5, alpha=.4)
    a.set_title("(c) random fractal carpet", fontsize=10)
    fig.tight_layout(); save(fig, "fractal_kinds.pdf")


# ---- fig:pipeline panels (Sec. 1) ---------------------------------------------------------------
def fig_carpets():
    for lab in (1, 2, 3):
        seed = int(np.random.default_rng([lab, 99]).integers(0, 1 << 32))
        h = carpet(256, 4, seed, 2)
        fig = plt.figure(figsize=(2, 2)); a = fig.add_axes([0, 0, 1, 1])
        a.imshow(h.T, origin="lower", cmap=CMAP, interpolation="nearest", vmin=0, vmax=1); a.set_axis_off()
        os.makedirs(FIGDIR, exist_ok=True); fig.savefig(f"{FIGDIR}/carpet_seed{lab}.png", dpi=200); plt.close(fig)
        print(f"    {FIGDIR}/carpet_seed{lab}.png   (high-permeability fraction {1 - h.mean():.3f})")


# ---- fig:det-carpet and fig:random-carpet (Sec. 3) ----------------------------------------------
def fig_model():
    plt.rcdefaults()

    def row(panels, name):
        fig, ax = plt.subplots(1, len(panels), figsize=(2.5 * len(panels), 2.7))
        for a, (lab, h) in zip(ax, panels):
            a.imshow(h.T, origin="lower", cmap=CMAP, extent=[0, 1, 0, 1], interpolation="nearest", vmin=0, vmax=1)
            for t in np.linspace(0, 1, 5):
                a.axhline(t, color="k", lw=0.5, alpha=.4); a.axvline(t, color="k", lw=0.5, alpha=.4)
            a.set_xticks([]); a.set_yticks([]); a.set_title(lab, fontsize=11)
        fig.tight_layout(); save(fig, name)
    row([(f"({'abc'[q]})", deterministic_carpet(L)) for q, L in enumerate((1, 2, 3))], "carpet_deterministic.pdf")
    row([(f"({'abc'[q]})", carpet(4 ** L, L, SEED_FIG, 2)) for q, L in enumerate((2, 3, 4))], "carpet_random.pdf")


# ---- fig:projector (Sec. 5.2) -------------------------------------------------------------------
def fig_projector():
    serif(); plt.rcParams.update({"font.size": 15})
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.0, 3.6), gridspec_kw={"width_ratios": [1.1, 1]})
    d = np.array([1.0, 0.35]); d /= np.linalg.norm(d); g = np.array([0.75, 0.95]); p = (g @ d) * d
    a.plot([-0.25 * d[0], 1.25 * d[0]], [-0.25 * d[1], 1.25 * d[1]], color="0.5", lw=6, alpha=0.35,
           solid_capstyle="butt")
    a.text(0.98, 0.2, r"range of $H$", ha="left", va="top", color="0.35")
    a.annotate("", g, (0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="k"))
    a.annotate("", p, (0, 0), arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#2166ac"))
    a.plot([p[0], g[0]], [p[1], g[1]], "--", color="#b2182b", lw=1.6)
    a.text(g[0] - 0.05, g[1] + 0.02, r"$g$", ha="right", va="bottom")
    a.text(0.55, 0.04, r"$\Pi_H\, g$", ha="left", va="top", color="#2166ac")
    m = (p + g) / 2
    a.text(m[0] + 0.04, m[1], r"$(I-\Pi_H)\,g$", ha="left", va="center", color="#b2182b")
    a.text(0.02, -0.32, r"$\min_x \|Hx-g\|^2 = \|(I-\Pi_H)\,g\|^2$", fontsize=14)
    n = np.array([-d[1], d[0]]); r = 0.06
    a.plot([p[0] - r * d[0], p[0] - r * d[0] + r * n[0], p[0] + r * n[0]],
           [p[1] - r * d[1], p[1] - r * d[1] + r * n[1], p[1] + r * n[1]], color="k", lw=0.9)
    a.set_xlim(-0.15, 1.75); a.set_ylim(-0.45, 1.15); a.set_aspect("equal"); a.axis("off"); a.set_title("(a)", fontsize=15)
    x = np.linspace(0, 1, 4001); eps_p = 1e-2
    for rho, col, ls in [(10, "#b2182b", "-"), (100, "#2166ac", "--")]:
        f, deg = filter_poly(rho, eps_p)
        xs = np.linspace(rho ** -0.5, 1, 100001)
        assert abs(f(0.0) - 1) < 1e-12 and np.abs(f(xs)).max() <= eps_p
        b.plot(x, f(x), ls, color=col, lw=1.6, label=rf"$\rho = {rho}$, degree ${deg}$")
        b.axvline(rho ** -0.5, color=col, lw=0.8, ls=":")
    b.axhspan(-eps_p, eps_p, color="0.85", zorder=0)
    b.text(0.98, 0.06, r"$|\Phi| \leq \varepsilon_{\mathrm{p}}$", ha="right", va="bottom", fontsize=14)
    b.set_xlabel(r"singular value $\sigma$ of $H_s$"); b.set_ylabel(r"$\Phi(\sigma)$")
    b.set_xlim(0, 1); b.set_ylim(-0.1, 1.05); b.set_yticks([0, 0.5, 1]); b.set_xticks([0, 0.5, 1])
    b.legend(frameon=False, fontsize=14, loc="upper right"); b.set_title("(b)", fontsize=15)
    fig.tight_layout(); save(fig, "projector_filter.pdf")


# ---- fig:circuit (Sec. 6.3) ---------------------------------------------------------------------
def fig_circuit():
    R = np.loadtxt("results/circuit.csv", delimiter=",")       # written by `python makeTables.py circuit`
    A, D, K = R[:, 2], R[:, 4], R[:, 5]; eps_p = 1e-2 / 3; s = np.arange(1, len(A) + 1)
    assert np.abs(A - K).max() <= eps_p and D.max() < 1e-9
    serif(); plt.rcParams.update({"font.size": 15})
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    a.axhspan(-eps_p, eps_p, color="0.85", zorder=0); a.axhline(0, color="0.4", lw=0.8)
    a.plot(s, A - K, "o", color="#2166ac", ms=7)
    a.set_xlabel("seed"); a.set_ylabel(r"$A_s - k_{\mathrm{eff},s}/k_{\max}$")
    a.set_ylim(-1.3 * eps_p, 1.3 * eps_p); a.set_xticks([1, 4, 8, 12, 16])
    a.text(0.97, 0.93, r"$|\cdot| \leq \varepsilon_{\mathrm{p}}$", transform=a.transAxes, ha="right", va="top",
           fontsize=14)
    a.ticklabel_format(axis="y", style="sci", scilimits=(0, 0)); a.set_title("(a)", fontsize=15)
    b.semilogy(s, D, "s", color="#b2182b", ms=7, mfc="none", mew=1.5)
    b.set_xlabel("seed"); b.set_ylabel(r"$|A_s - $ filtered value$|$"); b.set_ylim(1e-16, 1e-8)
    b.set_xticks([1, 4, 8, 12, 16]); b.set_title("(b)", fontsize=15)
    fig.tight_layout(); save(fig, "circuit_check.pdf")


# ---- fig:crossover (Sec. 7) ---------------------------------------------------------------------
def fig_crossover():
    serif(); plt.rcParams.update({"font.size": 12})
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    Ns = 2 ** np.arange(6, 21, 1)
    for eps, col, mk, lab in [(1e-2, "#b2182b", "o", r"10^{-2}"), (1e-4, "#2166ac", "s", r"10^{-4}")]:
        ax.plot(Ns, [classical_ops(N, eps) * T_OP for N in Ns], "-", marker=mk, markevery=2, ms=6, color=col,
                lw=1.8, label=rf"classical, $\varepsilon = {lab}$")
        ax.plot(Ns, [quantum_toffoli(N, eps) * T_TOF for N in Ns], "--", marker=mk, markevery=2, ms=6,
                mfc="white", color=col, lw=1.8, label=rf"quantum, $\varepsilon = {lab}$")
    ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xticks(2 ** np.arange(6, 21, 2))
    ax.set_xlabel(r"grid size $N$"); ax.set_ylabel("run time (s)")
    ax.set_ylim(1e-2, 1e12); ax.legend(frameon=False, fontsize=10.5, loc="lower right")
    fig.tight_layout(); save(fig, "crossover.pdf")


FIGURES = {
    "fractal_kinds": (fig_fractal_kinds, "figs/fractal_kinds.pdf (fig:fractal-kinds, Sec. 1)"),
    "carpets":       (fig_carpets,       "figs/carpet_seed{1,2,3}.png (fig:pipeline, Sec. 1)"),
    "model":         (fig_model,         "figs/carpet_deterministic.pdf, figs/carpet_random.pdf (Sec. 3)"),
    "projector":     (fig_projector,     "figs/projector_filter.pdf (fig:projector, Sec. 5.2)"),
    "circuit":       (fig_circuit,       "figs/circuit_check.pdf (fig:circuit, Sec. 6.3)"),
    "crossover":     (fig_crossover,     "figs/crossover.pdf (fig:crossover, Sec. 7)"),
}

if __name__ == "__main__":
    dispatch(sys.argv[1:], {"figures": FIGURES})
