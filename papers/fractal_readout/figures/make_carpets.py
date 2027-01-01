"""Carpet panels for the introduction figure (fig:pipeline).
Binary random carpet, base 4, L = 4 (256 x 256), randomized from level c = 2, p = 1/4,
oracle hash = 4-round Feistel with CNOT mixing, 8 ANDs per round (fractal/oracle/cheap/perms.py)."""
import os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '../scripts')
import sys, os

import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import perms; from harness import carpet
out = os.path.dirname(os.path.abspath(__file__))
P, w, tof, inj = perms.feistel_mix(R=4, inject='spread', ands_per_round=8)[:4]
L, N, c = 4, 4**4, 2
cmap = ListedColormap(["#2b6cb0", "#f2e8cf"])
for lab in (1, 2, 3):
    seed = int(np.random.default_rng([lab, 99]).integers(0, 1 << 32))
    h = carpet(P, w, N, L, seed, c, inj)
    fig = plt.figure(figsize=(2, 2)); a = fig.add_axes([0, 0, 1, 1])
    a.imshow(h.T, origin='lower', cmap=cmap, interpolation='nearest', vmin=0, vmax=1)
    a.set_axis_off(); fig.savefig(f"{out}/carpet_seed{lab}.png", dpi=200); plt.close(fig)
    print(lab, "high-k fraction %.3f" % (1 - h.mean()))
