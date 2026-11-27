"""makeFigures.py -- the figures of the paper, written to figs/ as PDF.

    python makeFigures.py              all five figures of the paper (about 10 minutes)
    python makeFigures.py mesh         just that one
    python makeFigures.py --list       names and destinations

figs/squareInclusion.pdf   (fig:cell(a), Sec. 2.1)    the square inclusion in the unit cell
figs/HomogenizationFEA.pdf (fig:cell(b), Sec. 2.1)    the Q4 mesh over the same cell, N = 8
figs/cells.pdf          (fig:cells, Sec. 5.1)      the three test cells at N = 16
figs/mesh.pdf           (fig:mesh, Sec. 5.2)       mesh refinement, N = 16 ... 1024, three cells
figs/error.pdf          (fig:mx-error, App. A.3)   measured error of the multiplexed preparation

Every number the text quotes about a figure is ASSERTED before the figure is
written. The test cells and the matrix-free operators are those of cells.py.
"""

import logging
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))     # tables/ and figs/ go to this folder
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from quantumpoissonhomogenization import cells, inversion
from quantumpoissonhomogenization.arithmetic import poisson_isometry, exact_unit

RHO = 10.0
plt.rcParams.update({"font.size": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "pdf.fonttype": 42})
logging.getLogger("fontTools").setLevel(logging.ERROR)   # old timestamps in the Computer Modern fonts
os.makedirs("figs", exist_ok=True)
STYLE = {"square": ("-", "k", "o"), "cross": ("--", "0.35", "s"), "laminate": (":", "0.55", "^")}

INCLUSION, MATRIX = "0.25", "0.68"                               # grey levels of the two phases


def _phases(ax, N):
    """The square cell of cells.chi on an N x N mesh, inclusion dark and matrix light, no axes."""
    img = cells.chi("square", N).reshape(N, N).T                  # rows y, columns x
    ax.imshow(img, origin="lower", extent=(0, 1, 0, 1), interpolation="nearest",
              cmap=matplotlib.colors.ListedColormap([MATRIX, INCLUSION]), vmin=0, vmax=1)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal"); ax.axis("off")
    return img


def draw_inclusion():
    """figs/squareInclusion.pdf (fig:cell(a)): the square inclusion centered in the unit cell."""
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    img = _phases(ax, 4)
    assert img.mean() == 0.25                                                 # "0.25 volume fraction"
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, fill=False, ec="0.15", lw=0.8))
    ax.add_patch(plt.Rectangle((0.25, 0.25), 0.5, 0.5, fill=False, ec="0.15", lw=0.8))
    fig.savefig("figs/squareInclusion.pdf", bbox_inches="tight", pad_inches=0.02)
    print("figs/squareInclusion.pdf")


def draw_inclusion_mesh(N=8):
    """figs/HomogenizationFEA.pdf (fig:cell(b)): the N x N Q4 mesh over the square cell."""
    fig, ax = plt.subplots(figsize=(2.0, 2.0))
    img = _phases(ax, N)
    assert img.mean() == 0.25                                                 # same cell as Figure 1
    for k in range(N + 1):
        ax.plot([k / N, k / N], [0, 1], color="0.15", lw=0.6)
        ax.plot([0, 1], [k / N, k / N], color="0.15", lw=0.6)
    x = np.arange(N) / N                                         # periodic: one node per (i, j), N^2 dofs
    X, Y = np.meshgrid(x, x)
    ax.plot(X.ravel(), Y.ravel(), "o", ms=2.2, color="k")                   # the N^2 unknowns
    edge = np.r_[x, 1.0]
    ax.plot(np.r_[np.ones(N + 1), x], np.r_[edge, np.ones(N)], "o", ms=2.2,  # their periodic images
            mfc="white", mec="k", mew=0.6)
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    fig.savefig("figs/HomogenizationFEA.pdf", bbox_inches="tight", pad_inches=0.02)
    print("figs/HomogenizationFEA.pdf")


def draw_spectrum():
    """figs/spectrum.pdf (fig:spectrum): eigenvalues of K^chi and of M, square inclusion, rho = 10."""
    from quantumpoissonhomogenization.inversion import operators, circulant
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 2.5), sharey=True)
    prev = None
    for N, ls, col in ((16, "-", "0.6"), (32, "--", "0.3"), (64, "-", "k")):
        A, St, K, Kc, chi = operators(N, RHO)
        Kih = circulant(lambda e: e ** -0.5, N)
        lk = np.linalg.eigvalsh(Kc); lk = lk[lk > 1e-9 * lk.max()]
        lm = np.linalg.eigvalsh(Kih @ Kc @ Kih); lm = lm[np.abs(lm) > 1e-9]
        assert abs(lm.min() * RHO - 1) < 1e-9 and abs(lm.max() - 1) < 1e-9      # "in [1/rho, 1]"
        inside = np.sum((lm > 1 / RHO + 1e-9) & (lm < 1 - 1e-9))
        assert inside == 2 * N - 1, (N, inside)                                 # "2N - 1 strictly between"
        r = lk.min() / lk.max()
        if prev is not None:
            assert 3.5 < prev / r < 4.2, (N, prev / r)                          # "about 4 per doubling"
        prev = r
        ax[0].loglog(np.arange(1, len(lk) + 1), lk / lk.max(), ls, color=col, lw=1.2, label=f"$N = {N}$")
        ax[1].loglog(np.arange(1, len(lm) + 1), lm, ls, color=col, lw=1.2)
        print(f"N = {N}: lmin/lmax(K^chi) = {r:.3e}; eigenvalues of M strictly inside: {inside}")
    for a in ax:
        a.set_xlabel("eigenvalue index (ascending)"); a.set_xlim(1, 5000); a.set_ylim(1e-4, 2)
    ax[0].legend(loc="lower right", frameon=False)
    for v, s in ((1 / RHO, r"$1/\rho$"), (1.0, "$1$")):
        ax[1].axhline(v, color="0.5", lw=0.8, ls=":"); ax[1].text(1.3, v * 1.3, s, fontsize=8)
    ax[0].set_ylabel("eigenvalue")
    ax[0].set_title(r"(a) $\mathbf{K}^{\chi}/\lambda_{\max}(\mathbf{K}^{\chi})$", fontsize=9)
    ax[1].set_title(r"(b) $\mathbf{M}$", fontsize=9)
    fig.tight_layout(); fig.savefig("figs/spectrum.pdf")
    print("figs/spectrum.pdf")


def draw_cells():
    """figs/cells.pdf (fig:cells): the three test cells at N = 16."""
    fig, ax = plt.subplots(1, 3, figsize=(5.0, 1.9))
    Nc = 16
    for a_, g in zip(ax, cells.GEOMETRIES):
        img = cells.chi(g, Nc).reshape(Nc, Nc).T                   # rows y, columns x
        a_.imshow(img, origin="lower", cmap="Greys", vmin=-0.4, vmax=1.3,
                  extent=(0, 1, 0, 1), interpolation="nearest")
        for k in range(Nc + 1):
            a_.axhline(k / Nc, color="0.85", lw=0.3); a_.axvline(k / Nc, color="0.85", lw=0.3)
        a_.set_xticks([0, 1]); a_.set_yticks([0, 1]); a_.tick_params(labelsize=7)
        a_.set_title(f"{g}, $v_f = {cells.chi(g, Nc).mean():.4g}$".replace("0.2344", "15/64")
                     .replace("0.25", "1/4").replace("0.5", "1/2"), fontsize=8)
    fig.tight_layout(); fig.savefig("figs/cells.pdf"); print("figs/cells.pdf")


def draw_mesh(Ns=(16, 32, 64, 128, 256, 512, 1024), rho=RHO, eps_p=1e-6):
    """figs/mesh.pdf (fig:mesh): kappa of K^chi and of Mtilde, the inverse error at fixed d, and the
    Toffoli count of U_V, for the three cells, N = 16 ... 1024; asserts every number Sec. 5.2 quotes."""
    import time
    rows = []
    for g in cells.GEOMETRIES:
        for N in Ns:
            t0 = time.time()
            c = cells.Cell(g, N, rho)
            lo, hi = cells.extreme_eigs(c)
            lk = cells.lambda_min_Kc(c)
            err, d = inversion.inverse_error(c, eps_p)
            delta, F = inversion.encoding_bits(N, rho, eps_p)
            lamK = 2 * (1 - np.cos(2 * np.pi / N))
            r = dict(geometry=g, N=N, kappa_M=1 / lo, lam_max=hi, kappa_Kc=cells.ALPHA / lk,
                     kappa_P=cells.ALPHA * rho / lamK, inv_err=err, d=d, F=F,
                     toffoli_uv=inversion.uv_counts(N, F)["toffoli"], seconds=time.time() - t0)
            rows.append(r)
            print(f"mesh {g:8s} N={N:5d} kappa(M)={r['kappa_M']:.10f} lmax={hi:.12f} "
                  f"kappa(Kc)={r['kappa_Kc']:.4g} kappa_P={r['kappa_P']:.4g} inverse err={err:.3e} d={d} "
                  f"F={F} Toffoli/U_V={r['toffoli_uv']:,} [{r['seconds']:.0f} s]", flush=True)
    # ---- assertions: every claim of Sec. 5.2
    _, d0, _, _ = inversion.inverse_plan(rho, eps_p)
    for r in rows:
        assert abs(r["kappa_M"] - rho) < 1e-6 * rho and abs(r["lam_max"] - 1) < 1e-8, r   # kappa = rho
        assert r["inv_err"] <= eps_p and r["d"] == d0, r                                   # within eps_p, flat d
        assert r["kappa_P"] > r["kappa_Kc"], r
    for g in cells.GEOMETRIES:
        k = [r["kappa_Kc"] for r in rows if r["geometry"] == g]
        ratios = np.array(k[1:]) / np.array(k[:-1])
        assert np.all(ratios > 3.5) and abs(ratios[-1] - 4) < 0.02, (g, ratios)          # Theta(N^2)
    tof = {r["N"]: r["toffoli_uv"] for r in rows if r["geometry"] == "square"}
    Fs = {r["N"]: r["F"] for r in rows if r["geometry"] == "square"}
    errs = [r["inv_err"] for r in rows]
    if Ns[0] == 16 and Ns[-1] == 1024:                                                 # Sec. 5.2 (c)
        assert (Fs[16], Fs[1024], tof[16], tof[1024]) == (39, 45, 33680, 44462), (Fs, tof)
        assert 4.1e-7 <= min(errs) and max(errs) <= 8.7e-7, (min(errs), max(errs))       # "4.1e-7 to 8.6e-7"
        kP = [r["kappa_P"] for r in rows if r["geometry"] == "square" and r["N"] == 1024][0]
        assert round(kP, -5) == 1.4e6, kP                                              # separate-factor bound, N = 1024
    print(f"mesh: inverse error {min(errs):.2e} to {max(errs):.2e} (eps_p = {eps_p:g}, d = {d0}); "
          f"F = {Fs[Ns[0]]} to {Fs[Ns[-1]]}; Toffolis per U_V {tof[Ns[0]]:,} (N={Ns[0]}) to {tof[Ns[-1]]:,} (N={Ns[-1]})")

    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.35))
    ndof = lambda g: [r["N"] ** 2 for r in rows if r["geometry"] == g]
    for g in cells.GEOMETRIES:
        ls, col, mk = STYLE[g]
        ax[0].loglog(ndof(g), [r["kappa_Kc"] for r in rows if r["geometry"] == g], ls, color=col,
                     marker=mk, ms=3, lw=1, label=r"$\kappa_{\mathrm{QSVT}}$, " + g)
        ax[1].loglog(ndof(g), [r["inv_err"] for r in rows if r["geometry"] == g], ls, color=col,
                     marker=mk, ms=3, lw=1, label=g)
    ax[0].loglog(ndof("square"), [r["kappa_M"] for r in rows if r["geometry"] == "square"], "-",
                 color="k", lw=2.2, label=r"$\kappa(\tilde{\mathbf{M}})$, all")
    ax[0].set_xlabel(r"$N_{\mathrm{dof}}$"); ax[0].set_ylabel("condition number seen by QSVT")
    ax[0].set_ylim(3, 3e7)
    ax[0].legend(frameon=False, fontsize=6, loc="lower right", bbox_to_anchor=(1.0, 0.12),
                 handlelength=1.6, labelspacing=0.25)
    ax[0].set_title(r"(a) $\kappa_{\mathrm{QSVT}}$ and $\kappa(\tilde{\mathbf{M}})$", fontsize=9)
    ax[1].axhline(eps_p, color="0.5", lw=0.8, ls="--")
    ax[1].text(ndof("square")[0], eps_p * 1.25, r"$\epsilon_p$", fontsize=8)
    ax[1].set_ylim(1e-7, 1e-5); ax[1].set_xlabel(r"$N_{\mathrm{dof}}$")
    ax[1].set_ylabel("relative energy-norm error")
    ax[1].set_title(f"(b) inverse, cell source, $d_t = {d0}$", fontsize=9)
    ax[2].semilogx(ndof("square"), [tof[N] / 1e3 for N in Ns], "-o", color="k", ms=3, lw=1)
    ax[2].set_xlabel(r"$N_{\mathrm{dof}}$"); ax[2].set_ylabel(r"Toffoli gates ($10^3$)")
    ax[2].set_title(r"(c) one application of $\mathcal{U}_V$", fontsize=9)
    ax[2].set_ylim(0, None)
    fig.tight_layout(); fig.savefig("figs/mesh.pdf"); print("figs/mesh.pdf")


def draw_error() -> None:
    """Figure 8, App. A.3 (fig:mx-error): the measured error of the prepared vector c~(k).

    (a) delta(k) = ||c~(k) - c(k)/||c(k)|| || against ||c(k)|| for every k != 0 at
        N = 64, F = 24, under the line 16 2^-F/||c||.
    (b) max over k of delta(k) 2^F / N against N, for F = 12, 16, ..., 32
        (the 42 cases), with the measured bound 6.
    Writes figs/error.pdf."""
    def errors(n, F):
        sv = poisson_isometry(n, F)
        amp, vreg, vex, treg, tex, ck = sv.simulate()
        assert ck["work_bits_left_set"] == 0 and ck["inputs_restored"] and ck["no_overflow"]
        return np.linalg.norm(amp - exact_unit(vex), axis=1), np.linalg.norm(vex, axis=1)

    # (a) one configuration, every k
    na, Fa = 6, 24
    ea, ca = errors(na, Fa)
    ua = 2.0 ** -Fa
    assert np.all(ea <= 6 * 2 ** na * ua)
    assert ca[np.argmax(ea)] < 0.1                      # the worst k is a short vector
    assert np.all(ea * ca <= 16 * ua)                   # delta(k) ||c(k)|| <= 16 u
    print(f"(a) N = {2**na}, F = {Fa}: max delta = {ea.max():.2e} at ||c|| = {ca[np.argmax(ea)]:.3f}; "
          f"max delta ||c|| 2^F = {(ea * ca).max() / ua:.2f}")

    # (b) the 42 cases
    Ns, Fs = range(2, 9), range(12, 33, 4)
    ratio = np.array([[errors(n, F)[0].max() * 2 ** F / 2 ** n for n in Ns] for F in Fs])
    assert ratio.max() <= 6
    print(f"(b) max delta 2^F/N over the 42 cases: {ratio.max():.2f} at N = {2 ** list(Ns)[ratio.max(0).argmax()]}")
    assert ratio[:, 2:].max() < 2                       # N >= 16
    print(f"(b) max delta 2^F/N for N >= 16: {ratio[:, 2:].max():.2f}")

    # figure
    with plt.rc_context({"font.size": 8, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6}):
        fig, (axa, axb) = plt.subplots(2, 1, figsize=(3.3, 4.6))
        ink, grid = "#333333", "#dddddd"

        axa.loglog(ca, ea, ".", ms=2.5, color="#2b6cb0", alpha=0.5)
        c = np.geomspace(ca.min(), 1, 50)
        axa.loglog(c, 16 * ua / c, "-", lw=1.2, color=ink)
        axa.text(0.075, 16 * ua / 0.075 * 1.25, r"$16 \cdot 2^{-F}/\|c\|_2$", color=ink)
        axa.set_xlabel(r"$\|c(k)\|_2$")
        axa.set_ylabel(r"$\delta(k)$")
        axa.set_title(rf"(a) every $k \neq 0$, $N = {2**na}$, $F = {Fa}$", fontsize=8)

        colors = plt.cm.Blues(np.linspace(0.35, 0.95, len(Fs)))
        markers = "os^Dvp"
        xs = [2 ** n for n in Ns]
        for F, row, col, mk in zip(Fs, ratio, colors, markers):
            axb.semilogx(xs, row, "-", marker=mk, ms=4, lw=1.2, color=col, label=rf"$F = {F}$")
        axb.axhline(6, color=ink, lw=1.0, ls="--")
        axb.text(xs[-1], 6.15, "measured bound 6", ha="right", va="bottom", color=ink)
        axb.set_xscale("log", base=2)
        axb.set_xticks(xs, [str(x) for x in xs])
        axb.set_ylim(0, 7.2)
        axb.set_xlabel(r"$N$")
        axb.set_ylabel(r"$\max_k \delta(k)\, 2^F / N$")
        axb.set_title("(b) the 42 cases", fontsize=8)
        axb.legend(ncol=3, fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.86),
                   handlelength=1.6, columnspacing=0.8)

        for ax in (axa, axb):
            ax.grid(True, color=grid, lw=0.5)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        fig.tight_layout()
        os.makedirs("figs", exist_ok=True)
        fig.savefig("figs/error.pdf")
        print("wrote figs/error.pdf")


FIGURES = {
    "inclusion": (draw_inclusion, "the square inclusion in the unit cell (fig:cell(a), Sec. 2.1)"),
    "inclusion_mesh": (draw_inclusion_mesh, "the Q4 mesh over the cell, N = 8 (fig:cell(b), Sec. 2.1)"),
    "cells":     (draw_cells,     "the three test cells (fig:cells, Sec. 5.1)"),
    "mesh":      (draw_mesh,      "mesh refinement, N = 16 ... 1024 (fig:mesh, Sec. 5.2)"),
    "error":     (draw_error,     "measured error of the multiplexed preparation (fig:mx-error, App. A.3)"),
}


def main(argv):
    if "--list" in argv:
        for k, (_, d) in FIGURES.items():
            print(f"  {k:<15} {d}")
        return
    wanted = [a for a in argv if not a.startswith("-")] or list(FIGURES)
    bad = [w for w in wanted if w not in FIGURES]
    if bad:
        raise SystemExit(f"unknown figure(s) {bad}; choose from {list(FIGURES)}")
    for name in wanted:
        fn, desc = FIGURES[name]
        print(f"{name}  ({desc})", flush=True)
        fn()
    print("\ndone")


if __name__ == "__main__":
    main(sys.argv[1:])
