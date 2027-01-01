"""Figure fig:circuit: gate-level readout circuit at N = 16 (16 seeds), from scripts/exp_circuit.log.
(a) circuit amplitude minus finite element k_eff/k_max per seed, with the band |.| <= eps_p;
(b) |circuit amplitude - filter applied to the SVD of H_s| per seed."""
import os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '../scripts')
import re, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
txt = open('../scripts/exp_circuit.log').read()
A = np.array([float(x) for x in re.findall(r'circuit A_s = ([0-9.]+)', txt)])
D = np.array([float(x) for x in re.findall(r'\|diff\| = ([0-9.e+-]+); g\^T', txt)])
K = np.array([float(x) for x in re.findall(r'k_eff/k_max = ([0-9.]+)', txt)])
eps_p = 1e-2 / 3; s = np.arange(1, len(A) + 1)
plt.rcParams.update({'font.size': 15, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.6))
a.axhspan(-eps_p, eps_p, color='0.85', zorder=0)
a.axhline(0, color='0.4', lw=0.8)
a.plot(s, A - K, 'o', color='#2166ac', ms=7)
a.set_xlabel('seed'); a.set_ylabel(r'$A_s - k_{\mathrm{eff},s}/k_{\max}$')
a.set_ylim(-1.3 * eps_p, 1.3 * eps_p); a.set_xticks([1, 4, 8, 12, 16])
a.text(0.97, 0.93, r'$|\cdot| \leq \varepsilon_{\mathrm{p}}$', transform=a.transAxes, ha='right', va='top', fontsize=14)
a.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
a.set_title('(a)', fontsize=15)
b.semilogy(s, D, 's', color='#b2182b', ms=7, mfc='none', mew=1.5)
b.set_xlabel('seed'); b.set_ylabel(r'$|A_s - $ filtered value$|$'); b.set_ylim(1e-16, 1e-8); b.set_xticks([1, 4, 8, 12, 16])
b.set_title('(b)', fontsize=15)
fig.tight_layout(); fig.savefig('circuit_check.pdf')
print(len(A), 'seeds; max |A - k| =', np.abs(A - K).max(), '; max circuit-filter =', D.max())
