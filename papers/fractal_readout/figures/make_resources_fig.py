"""Figure fig:num-res: Toffoli count of both readouts at N = 1024 versus tolerance (data: scripts/exp_resources.log)."""
import os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '../scripts')
import re, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
r = np.array([tuple(map(float, m)) for m in re.findall(
    r"rho=\s*(\S+) eps=\s*(\S+) inverse:.*?Toffoli=(\S+) \| projector:.*?Toffoli=(\S+)",
    open('../scripts/exp_resources.log').read())])
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
fig, ax = plt.subplots(figsize=(6.6, 3.4))
for rho, c, m in ((10, '#2166ac', 's'), (100, '#b2182b', 'o')):
    x = r[r[:, 0] == rho]
    ax.plot(x[:, 1], x[:, 3], m + '-', color=c, ms=5, label=rf'projector, $\rho = {rho}$')
    ax.plot(x[:, 1], x[:, 2], m + '--', color=c, ms=5, mfc='white', label=rf'inverse, $\rho = {rho}$')
ax.set_xscale('log'); ax.set_yscale('log'); ax.invert_xaxis()
ax.set_xlabel(r'tolerance $\varepsilon$'); ax.set_ylabel('Toffoli gates')
ax.legend(frameon=False, fontsize=11, loc='center left', bbox_to_anchor=(1.02, 0.5))
fig.tight_layout(); fig.savefig('readout_resources.pdf')
