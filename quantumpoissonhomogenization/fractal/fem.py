"""fem -- periodic bilinear Q4 finite elements on an N x N grid of unit cell [0,1]^2, one element per
fractal element, 2 x 2 Gauss points, element-wise permeability.

    keff(kcell)       2 x 2 effective permeability by the flux average of the cell problem (sparse LU)
    gradient(N)       G (8 N^2 x N^2, sparse) and the diagonal of W (Gauss weights, h^2 / 4)
    operators(N)      V = W^{1/2} G (K^+)^{1/2} (dense) and the diagonal of W
    ehat(N)           W^{1/2} E, E the unit macroscopic gradient along x at every Gauss point
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

Q = 1 / np.sqrt(3)
XI = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
GP = [(-Q, -Q), (Q, -Q), (Q, Q), (-Q, Q)]
CORN = [(0, 0), (1, 0), (1, 1), (0, 1)]


def _B(g):                                               # gradient on a unit-size element (h scales out in 2D)
    r, s = GP[g]; B = np.zeros((2, 4))
    for a, (xa, ya) in enumerate(XI):
        B[0, a] = xa * (1 + ya * s) / 2; B[1, a] = ya * (1 + xa * r) / 2
    return B


BS = [_B(g) for g in range(4)]
WG = 0.25                                                # Gauss weight on a unit-area element
KE = sum(WG * B.T @ B for B in BS)                       # 4 x 4 element stiffness, coefficient 1
FE = sum(WG * B.T for B in BS)                           # 4 x 2, integral of B^T


def conn(N):
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij"); i = i.ravel(); j = j.ravel()
    return np.stack([((i + cx) % N) * N + (j + cy) % N for cx, cy in CORN], 1)


def keff(kcell):
    """kcell: (N, N) element permeabilities (first index along x). Returns the 2 x 2 k_eff whose column d
    is the mean flux for the unit macroscopic gradient e_d."""
    N = kcell.shape[0]; k = kcell.ravel(); C = conn(N); n = N * N
    K = sp.csc_matrix(((k[:, None, None] * KE[None]).ravel(),
                       (np.repeat(C, 4, 1).ravel(), np.tile(C, (1, 4)).ravel())), shape=(n, n))
    F = np.zeros((n, 2))
    for d in range(2):
        np.add.at(F[:, d], C.ravel(), (-(k[:, None] * FE[None, :, d])).ravel())
    U = spla.splu(K[1:, 1:].tocsc(), permc_spec="MMD_AT_PLUS_A",
                  options=dict(SymmetricMode=True)).solve(F[1:])       # node 0 pinned
    U = np.vstack([np.zeros((1, 2)), U])
    ke = np.zeros((2, 2))
    for B in BS:
        grad = np.einsum("ca,eak->eck", B, U[C])
        ke += WG * (k[:, None, None] * (grad + np.eye(2)[None])).sum(0)
    return ke / n


def stiffness(N, k):
    """Sparse periodic stiffness matrix for element permeabilities k (length N^2) and the right-hand side
    of the cell problem for the gradient along x, node 0 not yet pinned."""
    C = conn(N); n = N * N
    K = sp.csr_matrix(((k[:, None, None] * KE[None]).ravel(),
                       (np.repeat(C, 4, 1).ravel(), np.tile(C, (1, 4)).ravel())), shape=(n, n))
    F = np.zeros(n); np.add.at(F, C.ravel(), (-(k[:, None] * FE[None, :, 0])).ravel())
    return K, F


def gradient(N):
    h = 1.0 / N; n = N * N; C = conn(N); rows, cols, vals = [], [], []
    for e in range(n):
        for g, B in enumerate(BS):
            for d in range(2):
                for a in range(4):
                    rows.append((4 * e + g) * 2 + d); cols.append(C[e, a]); vals.append(B[d, a] / h)
    G = sp.csr_matrix((vals, (rows, cols)), shape=(8 * n, n))
    return G, np.full(8 * n, h * h / 4)


def operators(N):
    G, Wd = gradient(N); G = G.toarray()
    lam, Qm = np.linalg.eigh(G.T @ (Wd[:, None] * G))
    Kph = Qm @ np.diag(np.where(lam > 1e-10 * lam.max(), 1 / np.sqrt(np.abs(lam)), 0)) @ Qm.T
    return np.sqrt(Wd)[:, None] * G @ Kph, Wd


def ehat(N):
    h = 1.0 / N
    return np.full(8 * N * N, h / 2) * np.tile([1.0, 0.0], 4 * N * N)
