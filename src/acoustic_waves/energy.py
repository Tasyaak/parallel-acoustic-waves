"""Float64 diagnostics for the staggered discrete acoustic energy."""

from __future__ import annotations

import numpy as np


def staggered_energy(
    p_next: np.ndarray,
    p_curr: np.ndarray,
    c: np.ndarray,
    fluid: np.ndarray,
    h: float,
    dt: float,
) -> float:
    """Return E^(n+1/2) for the adjacent pressure levels p_next and p_curr."""
    if h <= 0.0 or dt <= 0.0:
        raise ValueError(f"h and dt must be positive, got h={h}, dt={dt}")
    if not (p_next.shape == p_curr.shape == c.shape == fluid.shape):
        raise ValueError("pressure, speed, and fluid arrays must have matching shapes")

    p_next_f = np.asarray(p_next[fluid], dtype=np.float64)
    p_curr_f = np.asarray(p_curr[fluid], dtype=np.float64)
    c_f = np.asarray(c[fluid], dtype=np.float64)
    if np.any(c_f <= 0.0):
        raise ValueError("sound speed must be positive in fluid cells")

    velocity = (p_next_f - p_curr_f) / dt
    kinetic = 0.5 * h * h * np.sum(velocity * velocity / (c_f * c_f))

    vertical_faces = fluid[1:, :] & fluid[:-1, :]
    horizontal_faces = fluid[:, 1:] & fluid[:, :-1]
    next_vertical = (
        p_next[1:, :][vertical_faces].astype(np.float64)
        - p_next[:-1, :][vertical_faces].astype(np.float64)
    )
    curr_vertical = (
        p_curr[1:, :][vertical_faces].astype(np.float64)
        - p_curr[:-1, :][vertical_faces].astype(np.float64)
    )
    next_horizontal = (
        p_next[:, 1:][horizontal_faces].astype(np.float64)
        - p_next[:, :-1][horizontal_faces].astype(np.float64)
    )
    curr_horizontal = (
        p_curr[:, 1:][horizontal_faces].astype(np.float64)
        - p_curr[:, :-1][horizontal_faces].astype(np.float64)
    )
    stiffness = 0.5 * (
        np.sum(next_vertical * curr_vertical)
        + np.sum(next_horizontal * curr_horizontal)
    )
    return float(kinetic + stiffness)


def damping_energy_loss(
    p_next: np.ndarray,
    p_prev: np.ndarray,
    c: np.ndarray,
    sigma: np.ndarray,
    fluid: np.ndarray,
    h: float,
    dt: float,
) -> float:
    """Return dt*<v_c,Dv_c>, the nonnegative energy lost over one update."""
    if h <= 0.0 or dt <= 0.0:
        raise ValueError(f"h and dt must be positive, got h={h}, dt={dt}")
    if not (p_next.shape == p_prev.shape == c.shape == sigma.shape == fluid.shape):
        raise ValueError("pressure, coefficient, and fluid arrays must have matching shapes")

    c_f = np.asarray(c[fluid], dtype=np.float64)
    sigma_f = np.asarray(sigma[fluid], dtype=np.float64)
    if np.any(c_f <= 0.0):
        raise ValueError("sound speed must be positive in fluid cells")
    if np.any(sigma_f < 0.0):
        raise ValueError("damping must be nonnegative in fluid cells")

    centered_velocity = (
        np.asarray(p_next[fluid], dtype=np.float64)
        - np.asarray(p_prev[fluid], dtype=np.float64)
    ) / (2.0 * dt)
    return float(
        2.0
        * dt
        * h
        * h
        * np.sum(sigma_f * centered_velocity * centered_velocity / (c_f * c_f))
    )
