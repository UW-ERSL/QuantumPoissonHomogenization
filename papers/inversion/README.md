# Preconditioned inverse (papers/inversion)

`tutorial.ipynb` walks through Listings 1 to 3 of Sec. 4, each with its purpose and the output
printed in the paper: the package as a library, then the gate-level isometry, then the whole
inverse as one circuit. It is generated from the same constants the `listings` check asserts, so
run `makeTables.py tutorial` after changing a listing rather than editing the notebook.

Scripts for the paper *A Preconditioned Quantum Linear Solver for the Periodic Two-Phase Poisson Problem with
Mesh-Independent Condition Number*. The preconditioned operator `M = V^T Sigmatilde V` is block-encoded
with subnormalization 1 and condition number at most `rho` for every mesh size, and QSVT with the odd
polynomial `q_t` of degree `d_t = 2t - 1` block-encodes its inverse. The code is
`quantumpoissonhomogenization.inversion` and the modules it uses. Appendix A, the multiplexed
preparation of the length-8 vectors by CORDIC arithmetic, uses `quantumpoissonhomogenization.arithmetic`;
its scripts, formerly in `papers/multiplexed`, are merged here.

| command | reproduces | time |
|---|---|---|
| `python makeTables.py` | the six tables: `geometry`, `be_M`, `inverse`, `resources`, `cost`, `options` | about 2.5 minutes |
| `python makeTables.py inverse` | one table | |
| `python makeTables.py listings` | Listings 1 to 3 of Sec. 4, output compared with the paper | about 20 seconds |
| `python makeTables.py checks` | the eleven checks below | about 10 minutes |
| `python makeTables.py symbol` | Sec. 2.2: the closed-form symbol of `K` against assembly | seconds |
| `python makeTables.py isometry` | Secs. 3.4, 3.7: factorization, the circuit gate by gate, error and Toffoli count against N and F | about 30 seconds |
| `python makeTables.py full_unitary` | Sec. 3.7: encoding error `delta` in 42 cases and the nearby exact unitary | a few minutes |
| `python makeTables.py qsvt_degree` | Sec. 3.6: degree and sup norm of `q_t` | seconds |
| `python makeTables.py square` | Sec. 3.5: condition numbers and the gate-level encoding of `Mtilde` | about 4 minutes |
| `python makeTables.py inverse_dense` | Sec. 3.6: the inverse on four heat sources, dense | about 1 minute |
| `python makeTables.py qiskit_check` | Sec. 5.5: the inverse as one Qiskit circuit, N = 4 and 8, every stage against its matrix | about 2.5 minutes |
| `python makeTables.py worked` | App. A.1, A.2: the worked example at k = (3, 1), N = 16, F = 12 | seconds |
| `python makeTables.py rotation` | Proposition 2, first step: the rotation-mode bound on random angles | seconds |
| `python makeTables.py lemma` | Proposition 2, third step: the vectoring bounds on random integer vectorings | seconds |
| `python makeTables.py counts` | App. A.4: Toffoli and work-qubit counts against the gate lists | about 10 seconds |
| `python makeFigures.py` | `inclusion`, `inclusion_mesh`, `cells`, `mesh`, `error` | about 10 minutes |
| `python makeTables.py tutorial` | regenerates `tutorial.ipynb` from Listings 1 to 3 | seconds |

The baseline condition number of Sec. 5.2 uses the subnormalization `alpha = 16/3` of the encoding of
`K^chi / sigma_max` (`quantumpoissonhomogenization.cells.ALPHA`); when pyblockencode is installed,
`python makeTables.py square` cross-checks it.
