"""Reference (pure NumPy) masked five-point operator and explicit time step.

Implements docs/numerical_method.md sections 2 and 3. This module is the ground
truth for testing the Numba kernels: it is slow but deliberately simple.

Conventions: arrays have shape (ny, nx), index [j, i]; solid cells hold 0 as a
storage convention and are never read by the operator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Coefficients:
    """Per-cell coefficients of the update  p_new = a*p + b*p_prev + d*S(p).

    a = 2 / (1 + sigma dt)
    b = -(1 - sigma dt) / (1 + sigma dt)
    d = dt^2 c^2 / (h^2 (1 + sigma dt))
    all exactly 0 in solid cells.
    """

    a: np.ndarray
    b: np.ndarray
    d: np.ndarray


def neighbor_diff_sum(p: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    """S_q = sum over fluid face-neighbors r of q of (p_r - p_q); 0 in solid cells.

    This is h^2 * L_h p. Faces to solid cells or the box exterior are omitted
    (zero normal flux). Each fluid-fluid face is processed once, with opposite
    signs in its two cells, so the operator is exactly symmetric.
    """
    out = np.zeros_like(p)
    zero = p.dtype.type(0)

    # faces between rows j and j+1
    face = fluid[1:, :] & fluid[:-1, :]
    diff = np.where(face, p[1:, :] - p[:-1, :], zero)
    out[:-1, :] += diff  # cell j gets p_{j+1} - p_j
    out[1:, :] -= diff  # cell j+1 gets p_j - p_{j+1}

    # faces between columns i and i+1
    face = fluid[:, 1:] & fluid[:, :-1]
    diff = np.where(face, p[:, 1:] - p[:, :-1], zero)
    out[:, :-1] += diff
    out[:, 1:] -= diff
    return out


def laplacian(p: np.ndarray, fluid: np.ndarray, h: float) -> np.ndarray:
    """Masked discrete Laplacian L_h p = S / h^2."""
    return neighbor_diff_sum(p, fluid) / (h * h)


def build_coefficients(
    c: np.ndarray,
    sigma: np.ndarray,
    fluid: np.ndarray,
    dt: float,
    h: float,
    dtype: type | str = np.float64,
) -> Coefficients:
    """Precompute a, b, d in float64, zero them in solid cells, then cast to dtype."""
    sdt = sigma.astype(np.float64) * dt
    denom = 1.0 + sdt
    a = 2.0 / denom
    b = -(1.0 - sdt) / denom
    d = (dt * dt) * c.astype(np.float64) ** 2 / (h * h * denom)
    for arr in (a, b, d):
        arr[~fluid] = 0.0
    return Coefficients(a.astype(dtype), b.astype(dtype), d.astype(dtype))


def first_step(
    p0: np.ndarray, c: np.ndarray, fluid: np.ndarray, dt: float, h: float
) -> np.ndarray:
    """p^1 = p^0 + dt^2/2 * c^2 * L_h p^0   (initial rate p_t = 0, undamped start)."""
    c2 = c.astype(p0.dtype) ** 2
    p1 = p0 + 0.5 * dt * dt * c2 * laplacian(p0, fluid, h)
    p1[~fluid] = 0
    return p1


def reference_step(
    p_curr: np.ndarray, p_prev: np.ndarray, coef: Coefficients, fluid: np.ndarray
) -> np.ndarray:
    """One explicit step: returns p^{n+1} = a p^n + b p^{n-1} + d S(p^n). Not in place."""
    out = coef.a * p_curr + coef.b * p_prev + coef.d * neighbor_diff_sum(p_curr, fluid)
    out[~fluid] = 0
    return out