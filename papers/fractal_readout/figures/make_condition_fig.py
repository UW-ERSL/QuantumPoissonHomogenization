"""Figure fig:num-cond: condition numbers of K^chi_s and M_s under mesh refinement at L = 2
(data: scripts/exp_condition_l2.log)."""
import os, sys; os.chdir(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '../scripts')
import re, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows = [tuple(map(float, m)) for m in re.findall(
    r"N=\s*(\d+) L=(\d+) kappa\(K\) min (\S+) max (\S+) \| kappa\(M\)/rho min (\S+) max (\S+)",
    open('../scripts/exp_condition_l2.log').read())]
rows = [r for r in rows if r[1] == 2]
rho = 1e4; N = [r[0] for r in rows]
plt.rcParams.update({'font.size': 12, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
fig, ax = plt.subplots(figsize=(4.4, 3.3))
ax.fill_between(N, [r[2] for r in rows], [r[3] for r in rows], color='#b2182b', alpha=0.25, lw=0)
ax.plot(N, [r[3] for r in rows], 'o-', color='#b2182b', ms=4, label=r'$\kappa(K^{\chi_s})$')
ax.plot(N, [r[5] * rho for r in rows], 's-', color='#2166ac', ms=4, label=r'$\kappa(M_s)$')
ax.set_xscale('log', base=2); ax.set_yscale('log')
ax.set_xticks(N); ax.set_xticklabels([str(int(n)) for n in N])
ax.set_xlabel('$N$'); ax.set_ylabel('condition number'); ax.set_ylim(1e3, 1e7)
ax.legend(loc='upper left', frameon=False, fontsize=13)
fig.tight_layout(); fig.savefig('condition_numbers.pdf')
