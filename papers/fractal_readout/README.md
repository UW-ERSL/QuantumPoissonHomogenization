# Ensemble-mean readout for random fractal media (papers/fractal_readout)

Scripts for the paper *Quantum Amplitude-Estimation Readout of Effective Permeability in Random
Fractal Porous Media*. The medium is a binary random carpet on an `N x N` periodic Q4 grid
(`N = 4^L`); a reversible Feistel-type hash turns a seed and the ancestor digits of an element into
its rock type, and the readout returns the ensemble mean of `k_eff / k_max` over all seeds in
superposition. The projector (least-squares) readout is the main readout; the inverse readout is
kept as a baseline.

These scripts are self-contained: run them from any folder with the Python that has numpy, scipy,
matplotlib, qiskit and qiskit-aer installed. QSVT phases are computed by `scripts/qsp_phases.py`
(no pyqsp needed). Each script asserts the numbers the paper quotes; its output is saved next to it
as a `.log` file.

## Scripts (`scripts/`)

| script | claim asserted or result produced | section |
|---|---|---|
| `check_energy_readout.py` | the energy and preconditioned forms of k_eff agree with the flux-averaged FE solution to 1e-9 | 2.4 |
| `hash_table.py` | Table 2: 1000 seeds per candidate permutation, compared with independent draws | 3.4 |
| `check_oracle.py` | the Qiskit oracle reproduces the classical carpet; Toffoli counts of Table 4 | 3.5, 6 |
| `check_readout.py` | claims of Sec. 5.1 (inverse readout), 64 seeds at N = 16 and 64 | 5.1, 6.2 |
| `check_lsq_readout.py` | claims of Sec. 5.2 (projector readout), 64 seeds at N = 16 and 64 | 5.2, 6.2 |
| `check_lsq_identity.py` | the least-squares identity at rho = 1e4; polynomial degrees 640 and 63,969 | 5.3 |
| `exp_circuit.py` (+ `circuit_pipeline.py`, `qsp_phases.py`) | gate-level readout circuit vs filtered value and FE, 16 seeds (Figure 9) | 6.3 |
| `exp_seed_register.py` (+ `oracle_small.py`) | seed register and 4-bit hash in the circuit: amplitude = average over all 16 seeds (about 80 min) | 6.3 |
| `exp_condition_l2.py`, `exp_accuracy_lsq.py` | kappa(M_s) = rho up to N = 256; amplitude-estimation error vs eps | 6.3 |
| `exp_accuracy.py` | seed standard deviation 0.026 at N = 64 | 7 |
| `exp_classical_cost.py` | operations per unknown of one multigrid-preconditioned solve | 7 |
| `exp_crossover.py` | the classical and quantum run times of Figure 10 | 7 |
| `hash_trace.py` | the specification of P and T, and a traced pair of elements | App. A |
| `oracle_example.py`, `readout_example.py`, `circuit_example.py` | Listings 1, 2 and 3 | 6 |

Helper modules: `oracle.py` (geometry oracle, classical and Qiskit), `oracle_small.py` (the same
oracle with a 4-bit hash), `solver.py` (periodic Q4 finite element solver), `perms.py` and
`harness.py` (candidate permutations, classical carpet generator, independent-draw reference),
`check_readout.py` and `check_lsq_readout.py` (operators, polynomials, amplitude-estimation sampling).

## Figures (`figures/`)

`make_*.py` draw the data figures of the paper from the scripts and their logs, for example
`python figures/make_circuit_fig.py`. The output files are written into `figures/` and are not
committed. The TikZ figures (pipeline, block encoding, readout circuit) live in the paper source.
