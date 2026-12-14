"""Compiled serial explicit solver for the acoustic wave model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from acoustic_waves.model import Model
from acoustic_waves.operators import build_coefficients


@dataclass(frozen=True)
class SerialState:
    """Three distinct pressure levels used by the serial solver."""

    prev: np.ndarray
    curr: np.ndarray
    next: np.ndarray


@njit(cache=True, fastmath=False)
def serial_update(
    prev: np.ndarray,
    curr: np.ndarray,
    nxt: np.ndarray,
    fluid: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    d: np.ndarray,
) -> None:
    """Advance one time level using the serial masked five-point stencil."""
    ny, nx = curr.shape
    for j in range(ny):
        for i in range(nx):
            if not fluid[j, i]:
                nxt[j, i] = 0
                continue

            center = curr[j, i]
            flux = 0.0
            if j > 0 and fluid[j - 1, i]:
                flux += curr[j - 1, i] - center
            if j + 1 < ny and fluid[j + 1, i]:
                flux += curr[j + 1, i] - center
            if i > 0 and fluid[j, i - 1]:
                flux += curr[j, i - 1] - center
            if i + 1 < nx and fluid[j, i + 1]:
                flux += curr[j, i + 1] - center

            nxt[j, i] = (
                a[j, i] * center
                + b[j, i] * prev[j, i]
                + d[j, i] * flux
            )


# Explicit name used by the parallelization plan and external callers.
update_serial = serial_update


@njit(cache=True, fastmath=False)
def initialize_first_step(
    p0: np.ndarray,
    c: np.ndarray,
    fluid: np.ndarray,
    dt: float,
    h: float,
) -> np.ndarray:
    """Create p1 with p_t(0) = 0, using the same masked stencil."""
    ny, nx = p0.shape
    p1 = np.zeros_like(p0)
    scale = 0.5 * dt * dt

    for j in range(ny):
        for i in range(nx):
            if not fluid[j, i]:
                continue

            center = p0[j, i]
            laplacian = 0.0
            if j > 0 and fluid[j - 1, i]:
                laplacian += p0[j - 1, i] - center
            if j + 1 < ny and fluid[j + 1, i]:
                laplacian += p0[j + 1, i] - center
            if i > 0 and fluid[j, i - 1]:
                laplacian += p0[j, i - 1] - center
            if i + 1 < nx and fluid[j, i + 1]:
                laplacian += p0[j, i + 1] - center

            laplacian /= h * h
            p1[j, i] = center + scale * c[j, i] * c[j, i] * laplacian
    return p1


def _dtype(dtype: type | str) -> type:
    resolved = np.dtype(dtype).type
    if resolved not in (np.float32, np.float64):
        raise ValueError(f"compute dtype must be float32 or float64, got {dtype!r}")
    return resolved


def create_serial_state(
    model: Model,
    dtype: type | str = np.float64,
) -> tuple[SerialState, object]:
    """Allocate coefficients and the three pressure levels for a serial run."""
    dtype = _dtype(dtype)
    c = model.c.astype(dtype)
    sigma = model.sigma.astype(dtype)
    fluid = model.fluid_mask
    p0 = model.p0.astype(dtype)
    p1 = initialize_first_step(p0, c, fluid, model.dt, model.grid.h)

    coefficients = build_coefficients(
        c,
        sigma,
        fluid,
        model.dt,
        model.grid.h,
        dtype=dtype,
    )
    prev = np.array(p0, dtype=dtype, order="C")
    curr = np.array(p1, dtype=dtype, order="C")
    nxt = np.zeros(model.grid.shape, dtype=dtype, order="C")
    return SerialState(prev, curr, nxt), coefficients


def run_serial(
    model: Model,
    recurrence_steps: int,
    dtype: type | str = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Run recurrence updates and return the final previous/current levels."""
    if recurrence_steps < 0:
        raise ValueError("recurrence_steps must be nonnegative")

    state, coefficients = create_serial_state(model, dtype)
    prev = state.prev
    curr = state.curr
    nxt = state.next

    for _ in range(recurrence_steps):
        serial_update(
            prev,
            curr,
            nxt,
            model.fluid_mask,
            coefficients.a,
            coefficients.b,
            coefficients.d,
        )
        prev, curr, nxt = curr, nxt, prev

    nxt[:] = 0
    return prev, curr
