"""Networks and precision matrices for Part A.

Generators follow Cordoba, Varando, Bielza, Larranaga (2020), Algorithms 1 and 2,
with independent standard Gaussian entries as in their Section 4.1.
"""
import numpy as np
from scipy.linalg import qr

from common import edges_of

NETWORKS = ("er", "hub")
METHODS = ("dominance", "partial_orth")


def er_graph(seed, p=40, prob=0.1):
    """Erdos-Renyi adjacency matrix (symmetric boolean, empty diagonal)."""
    rng = np.random.default_rng([seed, p, 1101])
    iu = edges_of(p)
    A = np.zeros((p, p), dtype=bool)
    A[iu] = rng.random(len(iu[0])) < prob
    return A | A.T


def hub_graph(seed, p=40, n_hubs=None, size=10):
    """Disjoint stars of `size` nodes with randomly assigned membership and node order."""
    n_hubs = p // size if n_hubs is None else n_hubs
    if n_hubs * size != p:
        raise ValueError("n_hubs * size must equal p")
    rng = np.random.default_rng([seed, p, 1202])
    perm = rng.permutation(p)
    A = np.zeros((p, p), dtype=bool)
    for k in range(n_hubs):
        nodes = perm[k * size:(k + 1) * size]
        A[nodes[0], nodes[1:]] = True
    return A | A.T


def graph(network, seed, p=40):
    return {"er": er_graph, "hub": hub_graph}[network](seed, p)


def dominance(seed, A):
    """Algorithm 1: Gaussian entries on the edges, then a dominant diagonal."""
    p = A.shape[0]
    rng = np.random.default_rng([seed, p, 2101])
    iu = edges_of(p)
    M = np.zeros((p, p))
    M[iu] = rng.standard_normal(len(iu[0])) * A[iu]
    M = M + M.T
    M[np.diag_indices(p)] = np.abs(M).sum(axis=1) + rng.uniform(0.0, 1.0, p)
    return M


def partial_orth(seed, A):
    """Algorithm 2: orthogonalise row i against the span of earlier non-neighbours."""
    p = A.shape[0]
    rng = np.random.default_rng([seed, p, 2202])
    R = rng.standard_normal((p, p))
    for i in range(p):
        earlier = [j for j in range(i) if not A[i, j]]
        v = R[i]
        if earlier:
            basis, _ = qr(R[earlier].T, mode="economic")
            for _ in range(2):              # second pass removes rounding error
                v = v - basis @ (basis.T @ v)
        R[i] = v / np.linalg.norm(v)
    M = R @ R.T
    off = ~(A | np.eye(p, dtype=bool))
    if np.abs(M[off]).max() > 1e-10:
        raise RuntimeError("partial orthogonalization left a non-zero on a missing edge")
    M[off] = 0.0
    return 0.5 * (M + M.T)


def unit_diagonal(M):
    d = np.sqrt(np.diag(M))
    Q = M / np.outer(d, d)
    Q[np.diag_indices(M.shape[0])] = 1.0
    return Q


def raise_lmin(Q, target):
    """Q with unit diagonal -> (Q + c I) / (1 + c), whose smallest eigenvalue is `target`."""
    lmin = float(np.linalg.eigvalsh(Q)[0])
    if lmin >= target:
        return Q
    c = (target - lmin) / (1.0 - target)
    out = Q / (1.0 + c)
    out[np.diag_indices(Q.shape[0])] = 1.0
    return out


def precision(network, method, seed, p=40):
    """(A, Q) with Q on the unit-diagonal scale, before any lambda_min matching."""
    A = graph(network, seed, p)
    M = {"dominance": dominance, "partial_orth": partial_orth}[method](seed, A)
    return A, unit_diagonal(M)


def matched_precision(network, method, seed, p=40):
    """(A, Q, record): both methods on one graph, the lower lambda_min raised to the higher.

    The brief asks for comparable lambda_min when the methods differ. The shift keeps
    the support and the unit diagonal, and shrinks every off-diagonal by one factor.
    """
    A, dom = precision(network, "dominance", seed, p)
    _, orth = precision(network, "partial_orth", seed, p)
    before = {"dominance": float(np.linalg.eigvalsh(dom)[0]),
              "partial_orth": float(np.linalg.eigvalsh(orth)[0])}
    target = max(before.values())
    Q = raise_lmin({"dominance": dom, "partial_orth": orth}[method], target)
    return A, Q, dict(lmin_before=before[method], lmin_after=float(np.linalg.eigvalsh(Q)[0]))


def sample(Q, N, seed):
    """N draws from N(0, Q^-1). S is the centred sample covariance of the lecture notes."""
    rng = np.random.default_rng([seed, N, Q.shape[0], 3101])
    C = np.linalg.cholesky(np.linalg.inv(Q))
    X = (C @ rng.standard_normal((Q.shape[0], N))).T
    Xc = X - X.mean(axis=0)
    return Xc, Xc.T @ Xc / N
