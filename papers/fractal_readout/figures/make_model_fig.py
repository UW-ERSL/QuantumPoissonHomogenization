"""Figures for Section 3: fig:det-carpet = deterministic base-4 carpet, L = 1, 2, 3;
fig:random-carpet = one realization of the binary random carpet, p = 1/4, c = 2, at L = 2, 3, 4.
Same seed in all random panels, so each level refines the previous one. Hash: 4-round Feistel with
CNOT mixing (fractal/oracle/cheap/perms.py), as in the oracle of Section 3."""
import os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '../scripts')
import sys, os

import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import perms; from harness import carpet
out = os.path.dirname(os.path.abspath(__file__))
P, w, _, inj = perms.feistel_mix(R=4, inject='spread', ands_per_round=8)[:4]
cmap = ListedColormap(["#2b6cb0", "#f2e8cf"])
def det_carpet(L):
    N = 4**L; n = 2 * L; i, j = np.meshgrid(np.arange(N), np.arange(N), indexing='ij'); h = np.zeros((N, N), bool)
    for l in range(1, L + 1):
        a = (i >> (n - 2 * l)) & 3; b = (j >> (n - 2 * l)) & 3; h |= np.isin(a, (1, 2)) & np.isin(b, (1, 2))
    return h
seed = int(np.random.default_rng([1, 99]).integers(0, 1 << 32))
def panel_row(panels, fname):
    fig, ax = plt.subplots(1, len(panels), figsize=(2.5 * len(panels), 2.7))
    for a, (lab, h) in zip(ax, panels):
        a.imshow(h.T, origin='lower', cmap=cmap, extent=[0, 1, 0, 1], interpolation='nearest', vmin=0, vmax=1)
        for t in np.linspace(0, 1, 5): a.axhline(t, color='k', lw=0.5, alpha=.4); a.axvline(t, color='k', lw=0.5, alpha=.4)
        a.set_xticks([]); a.set_yticks([]); a.set_title(lab, fontsize=11)
        print(fname, lab, h.shape[0], "inclusion fraction %.3f" % h.mean())
    fig.tight_layout(); fig.savefig(f"{out}/{fname}")
panel_row([(f"({'abc'[q]})", det_carpet(L)) for q, L in enumerate((1, 2, 3))], "carpet_deterministic.pdf")
panel_row([(f"({'abc'[q]})", carpet(P, w, 4**L, L, seed, 2, inj)) for q, L in enumerate((2, 3, 4))], "carpet_random.pdf")
