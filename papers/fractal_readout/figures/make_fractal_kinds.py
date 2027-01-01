"""Figure for the introduction (fig:fractal-kinds): three kinds of fractal models of porous media.
(a) capillary bundle with a fractal (power-law) distribution of radii; (b) fractal tree network
(binary branching, Murray's law for widths); (c) one realization of the random carpet of Section 3
(p = 1/4, c = 2, L = 3, same hash and seed as Fig. 3). Blue = high permeability, beige = low."""
import os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '../scripts')
import sys, os

import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle, Polygon
import perms; from harness import carpet
out = os.path.dirname(os.path.abspath(__file__))
BLUE, BEIGE = "#2b6cb0", "#f2e8cf"
fig, ax = plt.subplots(1, 3, figsize=(7.5, 2.7))
for a in ax: a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])

# (a) capillary bundle: N(>=r) ~ r^-D with D = 1.5; radii r_k = r_max 2^-k, counts doubling-ish
a = ax[0]; a.add_patch(Rectangle((0, 0), 1, 1, color=BEIGE))
D, rmax = 1.5, 0.028
widths = []
for k in range(3):
    r = rmax * 2.0**-k; n = int(round(2.0**(D * k)))      # number of tubes of radius r_k
    widths += [2 * r] * n
rng = np.random.default_rng(3); rng.shuffle(widths)
gap = (1 - sum(widths)) / (len(widths) + 1); y = gap
for wdt in widths:
    a.add_patch(Rectangle((0, y), 1, wdt, color=BLUE)); y += wdt + gap
a.set_title("(a) capillary bundle", fontsize=10)

# (b) fractal tree: binary branching, widths scale 2^(-1/3) (Murray), lengths 2^(-1/2)
a = ax[1]; a.add_patch(Rectangle((0, 0), 1, 1, color=BEIGE))
def branch(x, y, ang, length, width, level):
    if level == 0: return
    x2, y2 = x + length * np.cos(ang), y + length * np.sin(ang)
    nx, ny = -np.sin(ang) * width / 2, np.cos(ang) * width / 2
    a.add_patch(Polygon([(x + nx, y + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x - nx, y - ny)], color=BLUE, lw=0))
    for s in (+1, -1):
        branch(x2, y2, ang + s * 0.6 / (1 + 0.15 * (6 - level)), length / np.sqrt(2), width * 2**(-1/3), level - 1)
branch(0.0, 0.5, 0.0, 0.30, 0.07, 6)
a.set_title("(b) fractal tree network", fontsize=10)

# (c) random carpet, same hash and seed as Fig. 3
a = ax[2]
P, w, _, inj = perms.feistel_mix(R=4, inject='spread', ands_per_round=8)[:4]
seed = int(np.random.default_rng([1, 99]).integers(0, 1 << 32))
h = carpet(P, w, 64, 3, seed, 2, inj)
a.imshow(h.T, origin='lower', cmap=ListedColormap([BLUE, BEIGE]), extent=[0, 1, 0, 1], interpolation='nearest', vmin=0, vmax=1)
for t in np.linspace(0, 1, 5): a.axhline(t, color="k", lw=0.5, alpha=.4); a.axvline(t, color="k", lw=0.5, alpha=.4)
a.set_title("(c) random fractal carpet", fontsize=10)
print("tubes per radius:", [int(round(2.0**(D * k))) for k in range(3)], "carpet inclusion fraction %.3f" % h.mean())
fig.tight_layout(); fig.savefig(f"{out}/fractal_kinds.pdf"); 
