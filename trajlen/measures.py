"""Length and radius of a state curve in its first two principal components. Pure functions, no I/O.

For a (T, k) window: centre it, project onto the two leading principal components (SVD), then

    raw_2pc     L   = sum of the distances between consecutive projected points (the length in [H, Fig. 2])
    rms_radius  rho = root-mean-square distance of the projected points from their mean
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

REL_DEGENERATE = 1e-12


class DegenerateTrajectoryError(ValueError):
    """T < 2, or RMS radius below REL_DEGENERATE * mean ||y|| (relative, so scale does not matter)."""


def arc_length(path: np.ndarray) -> float:
    p = np.asarray(path, dtype=float)
    if p.ndim != 2:
        raise ValueError(f"path must be 2-D (T, d); got {p.shape}")
    if p.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def pca(states: np.ndarray, n: int = 2) -> Tuple[np.ndarray, np.ndarray]:
    """Project the centred (T, k) matrix onto its first ``n`` principal components. Returns (projection (T, n),
    all eigenvalues of the covariance, descending). Missing columns (rank < n) are zero. Signs are arbitrary;
    no measure here depends on them."""
    X = np.asarray(states, dtype=float)
    Xc = X - X.mean(axis=0, keepdims=True)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    T = X.shape[0]
    proj = np.zeros((T, n))
    n_eff = min(n, Vt.shape[0])
    proj[:, :n_eff] = Xc @ Vt[:n_eff].T
    return proj, S ** 2 / max(T - 1, 1)


def rms_radius(proj: np.ndarray) -> float:
    c = proj - proj.mean(axis=0, keepdims=True)
    return float(np.sqrt((c ** 2).sum(axis=1).mean()))


def measures(states: np.ndarray) -> Dict[str, float]:
    """Length and radius of one measurement window. Raises DegenerateTrajectoryError."""
    X = np.asarray(states, dtype=float)
    if X.ndim != 2:
        raise ValueError("states must be (T, k)")
    if X.shape[0] < 2:
        raise DegenerateTrajectoryError(f"T = {X.shape[0]} < 2")
    proj, _ = pca(X, 2)
    r = rms_radius(proj)
    scale = float(np.linalg.norm(X, axis=1).mean())
    if not (scale > 0) or r < REL_DEGENERATE * scale:
        raise DegenerateTrajectoryError(f"RMS radius {r:.3e} below {REL_DEGENERATE:g} x mean||y|| = {scale:.3e}")
    return {"T": X.shape[0], "raw_2pc": arc_length(proj), "rms_radius": r}
