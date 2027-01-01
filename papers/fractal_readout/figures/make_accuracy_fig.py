"""Figure fig:num-acc: projector-readout error and query counts of both readouts versus tolerance, N = 64
(data: scripts/exp_accuracy_lsq.log, scripts/exp_accuracy.log)."""
import os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '../scripts')
import re, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
lsq = np.array([tuple(map(float, m)) for m in re.findall(
    r"eps=\s*(\S+) degree=.*?x5 runs (\S+)\) poly err=(\S+) AE median-of-5 p95 err=(\S+)",
    open('../scripts/exp_accuracy_lsq.log').read())])
log = open('../scripts/exp_accuracy.log').read(); log = log[log.index('N=64'):]
inv = np.array([tuple(map(float, m)) for m in re.findall(r"eps=\s*(\S+) D=.*?x5 runs (\S+)\)", log)])
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
fig, (a, b) = plt.subplots(1, 2, figsize=(8.4, 3.4))
eps = lsq[:, 0]; e = np.array([eps.min(), eps.max()])
a.plot(e, 2 * e / 3, 'k--', lw=1, label=r'bound $2\varepsilon/3$')
a.plot(eps, lsq[:, 3], 'o-', color='#b2182b', ms=5, label='95th percentile')
a.plot(eps, lsq[:, 2], 's-', color='#2166ac', ms=5, label='filter')
a.set_xscale('log'); a.set_yscale('log'); a.invert_xaxis()
a.set_xlabel(r'tolerance $\varepsilon$'); a.set_ylabel('error'); a.set_ylim(1e-7, 30); a.legend(frameon=False, fontsize=11, loc='upper right')
a.set_title('(a)', fontsize=12)
b.plot(inv[:, 0], inv[:, 1], 's--', color='#2166ac', ms=5, mfc='white', label='inverse')
b.plot(eps, lsq[:, 1], 'o-', color='#b2182b', ms=5, label='projector')
b.plot(e, lsq[0, 1] * eps[0] / e, 'k:', lw=1, label=r'$\propto 1/\varepsilon$')
b.set_xscale('log'); b.set_yscale('log'); b.invert_xaxis()
b.set_xlabel(r'tolerance $\varepsilon$'); b.set_ylabel('queries'); b.legend(frameon=False, fontsize=11)
b.set_title('(b)', fontsize=12)
fig.tight_layout(); fig.savefig('readout_accuracy.pdf')
