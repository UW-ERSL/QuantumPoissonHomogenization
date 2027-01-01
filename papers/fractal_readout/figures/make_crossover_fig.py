"""Figure fig:crossover: run time of Monte Carlo on one classical core and of the projector readout on a
surface-code computer versus N, for two tolerances (model of scripts/exp_crossover.py)."""
import os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '../scripts')
import sys, matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from exp_crossover import quantum, classical, T_OP, T_TOF
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
fig, ax = plt.subplots(figsize=(6.6, 4.2))
Ns = 2 ** np.arange(6, 21, 1)
for eps, col, mk, lab in [(1e-2, '#b2182b', 'o', r'10^{-2}'), (1e-4, '#2166ac', 's', r'10^{-4}')]:
    ax.plot(Ns, [classical(N, eps) * T_OP for N in Ns], '-', marker=mk, markevery=2, ms=6, color=col, lw=1.8,
            label=rf'classical, $\varepsilon = {lab}$')
    ax.plot(Ns, [quantum(N, eps) * T_TOF for N in Ns], '--', marker=mk, markevery=2, ms=6, mfc='white', color=col,
            lw=1.8, label=rf'quantum, $\varepsilon = {lab}$')
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xticks(2 ** np.arange(6, 21, 2))
ax.set_xlabel(r'grid size $N$'); ax.set_ylabel('run time (s)')
ax.set_ylim(1e-2, 1e12); ax.legend(frameon=False, fontsize=10.5, loc='lower right')
fig.tight_layout(); fig.savefig('crossover.pdf')
for eps in (1e-2, 1e-4):
    r = np.array([classical(N, eps) * T_OP / (quantum(N, eps) * T_TOF) for N in Ns]); k = np.argmax(r > 1)
    print(eps, 'crossover between N = 2^%d and 2^%d' % (np.log2(Ns[k - 1]), np.log2(Ns[k])),
          'time there %.2e s' % (quantum(Ns[k], eps) * T_TOF))
