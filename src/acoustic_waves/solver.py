"""Compiled serial and CPU-parallel explicit acoustic solvers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
from numba import config as numba_config
from numba import get_num_threads, njit, prange, set_num_threads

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


@njit(cache=True, parallel=True, fastmath=False)
def parallel_update(
    prev: np.ndarray,
    curr: np.ndarray,
    nxt: np.ndarray,
    fluid: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    d: np.ndarray,
) -> None:
    ny, nx = curr.shape
    for j in prange(ny):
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


update_parallel = parallel_update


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


def _validate_run_arguments(recurrence_steps: int, threads: int | None) -> None:
    if (
        isinstance(recurrence_steps, (bool, np.bool_))
        or not isinstance(recurrence_steps, (int, np.integer))
        or recurrence_steps < 0
    ):
        raise ValueError("recurrence_steps must be a nonnegative integer")
    if threads is not None and (
        isinstance(threads, (bool, np.bool_))
        or not isinstance(threads, (int, np.integer))
        or not 1 <= threads <= numba_config.NUMBA_NUM_THREADS
    ):
        raise ValueError(f"threads must be an integer in 1..{numba_config.NUMBA_NUM_THREADS}")


def run_parallel(
    model: Model,
    recurrence_steps: int,
    dtype: type | str = np.float64,
    threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return levels k and k+1 after k recurrences; restore the caller's thread count."""
    _validate_run_arguments(recurrence_steps, threads)
    original_threads = get_num_threads()
    try:
        if threads is not None:
            set_num_threads(int(threads))
        state, coefficients = create_serial_state(model, dtype)
        prev, curr, nxt = state.prev, state.curr, state.next
        update = parallel_update
        for _ in range(recurrence_steps):
            update(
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
    finally:
        set_num_threads(original_threads)


def iter_frames(
    model: Model,
    recurrence_steps: int | None = None,
    dtype: type | str = np.float64,
    backend: str = "parallel",
    threads: int | None = None,
    snapshot_stride: int | None = None,
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (step, time_s, pressure) copies at the stride, including initial/final levels.

    Frames do not alias reusable solver buffers. Thread settings are restored before
    each yield, so pausing or closing the iterator leaves the caller's setting intact.
    """
    if backend not in ("serial", "parallel"):
        raise ValueError("backend must be serial or parallel")
    if backend == "serial" and threads is not None:
        raise ValueError("threads is only supported by the parallel backend")
    if recurrence_steps is None:
        recurrence_steps = model.n_steps - 1
    if snapshot_stride is None:
        snapshot_stride = model.config.snapshot_stride
    _validate_run_arguments(recurrence_steps, threads)
    if (
        isinstance(snapshot_stride, (bool, np.bool_))
        or not isinstance(snapshot_stride, (int, np.integer))
        or snapshot_stride < 1
    ):
        raise ValueError("snapshot_stride must be a positive integer")

    state, coefficients = create_serial_state(model, dtype)
    prev, curr, nxt = state.prev, state.curr, state.next
    update = serial_update if backend == "serial" else parallel_update
    final_step = recurrence_steps + 1
    yield 0, 0.0, prev.copy()
    if snapshot_stride == 1 or final_step == 1:
        yield 1, model.dt, curr.copy()

    completed = 1
    while completed < final_step:
        target = min((completed // snapshot_stride + 1) * snapshot_stride, final_step)
        original_threads = get_num_threads() if backend == "parallel" else None
        try:
            if threads is not None:
                set_num_threads(int(threads))
            for _ in range(completed, target):
                update(
                    prev, curr, nxt, model.fluid_mask,
                    coefficients.a, coefficients.b, coefficients.d,
                )
                prev, curr, nxt = curr, nxt, prev
        finally:
            if original_threads is not None:
                set_num_threads(original_threads)
        completed = target
        yield completed, completed * model.dt, curr.copy()
