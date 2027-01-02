# Ensemble-mean readout for random fractal media (papers/fractal_readout)

`tutorial.ipynb` walks through Listings 1 to 3 of Sec. 6, each with its purpose and the output printed in
the paper: the geometry oracle, then the ensemble-mean readout in the reference implementation, then the
readout for one seed as one gate-level circuit. It is generated from the same constants the `listings`
check asserts, so run `python makeTables.py tutorial` after changing a listing rather than editing the
notebook.

Scripts for the paper *Quantum Amplitude-Estimation Readout of Effective Permeability in Random Fractal
Porous Media*. The medium is a binary random carpet on an `N x N` periodic Q4 grid, `N = 4^L`; a
reversible Feistel-type hash of the seed and of the base-4 digits of an element decides whether the element
is a low-permeability inclusion. With `H_s = Sigmatilde_s^{1/2} V` and `g_s = Sigmatilde_s^{1/2} ehat`,
`k_eff,s / k_max = g_s^T (I - Pi_{H_s}) g_s`; the Chebyshev filter `Phi` of degree
`D_Phi = 2 ceil(sqrt(rho)/2 ln(2/eps_p))` approximates `I - Pi`, and amplitude estimation reads out the
average of `g_s^T Phi(H_s H_s^T) g_s` over all seeds in superposition. The code is
`quantumpoissonhomogenization.fractal`.

| command | reproduces | time |
|---|---|---|
| `python makeTables.py` | the two tables: `hash` (Table 2), `oracle_cost` (Table 3) | about 10 minutes, 4 processes |
| `python makeTables.py oracle_cost` | one table | about 1 minute |
| `python makeTables.py checks` | the ten checks below | about 15 minutes |
| `python makeTables.py energy` | Sec. 2.4: energy and preconditioned forms of `k_eff` against the flux-averaged FE solution | seconds |
| `python makeTables.py inverse` | Sec. 5.1: the inverse readout, 64 seeds, `N = 16` and `64`, against FE; amplitude estimation | a few minutes |
| `python makeTables.py projector` | Sec. 5.2: the projector readout, 64 seeds, `N = 16` and `64`; the filter bound; 41,470 queries | a few minutes |
| `python makeTables.py lsq_identity` | Sec. 5.3: the least-squares form at `rho = 1e4`; degrees 640 and 63,969 | seconds |
| `python makeTables.py condition` | Sec. 6.3: `kappa(M_s) = rho` and `kappa(K^chi_s)` up to `N = 256`, 8 seeds | a few minutes |
| `python makeTables.py accuracy` | Sec. 6.3: amplitude-estimation error against `eps` | seconds after `projector` |
| `python makeTables.py seed_std` | Sec. 7: seed standard deviation 0.026 at `N = 64` | seconds after `projector` |
| `python makeTables.py classical_cost` | Sec. 7: operations per unknown of one multigrid-preconditioned solve | about 1 minute |
| `python makeTables.py uv_precision` | Sec. 7: block error of the compiled `U_V` against its fractional bits `F`, the readout error it causes, and `F` at `N = 1024` | about 1 minute |
| `python makeTables.py crossover` | Sec. 7, Figure 10: classical and quantum run times and where they cross | seconds |
| `python makeTables.py hash_trace` | App. A: the specification of `P` and `T`, and a traced pair of elements | seconds |
| `python makeTables.py circuits` | the two gate-level runs below | about 2 hours |
| `python makeTables.py circuit` | Sec. 6.3: the readout circuit for 16 seeds at `N = 16` against the filter and FE; writes `results/circuit.csv` | about 45 minutes |
| `python makeTables.py seed_register` | Sec. 6.3: all 16 seeds of a 4-bit hash in superposition, oracle inside the circuit | about 80 minutes |
| `python makeTables.py listings` | Listings 1 to 3 of Sec. 6, output compared with the paper | about 1 minute |
| `python makeTables.py tutorial` | regenerates `tutorial.ipynb` from Listings 1 to 3 | seconds |
| `python makeFigures.py` | `fractal_kinds`, `carpets`, `model`, `projector`, `circuit`, `crossover` | seconds |

`results/circuit.csv` is committed, so `python makeFigures.py circuit` draws Figure 9 without the 45-minute
run; `python makeTables.py circuit` rewrites it. The checks `accuracy` and `seed_std` reuse the spectra that
`projector` caches in the temporary folder. Aer runs the gate-level circuits on one thread, so the run times
above are for one core. The TikZ figures of the paper (pipeline, oracle, block encoding, readout circuit)
are part of the paper source, not of this folder.
