"""Uniform cell-centered Cartesian grid and time-step helpers.

Conventions (see docs/numerical_method.md, sections 1 and 4):
- arrays have shape (ny, nx); index [j, i] <-> (x_i, y_j)
- cell centers: x_i = (i + 1/2) h, y_j = (j + 1/2) h
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Operational CFL limit from numerical_method.md (theory: nu < 1/sqrt(2)).
CFL_LIMIT = 0.65

_INT_TOL = 1e-9


def integer_ratio(value: float, h: float, name: str) -> int:
    """Return value / h as an int; raise if it is not an integer within tolerance."""
    if h <= 0.0:
        raise ValueError(f"h must be positive, got {h}")
    ratio = value / h
    rounded = round(ratio)
    if abs(ratio - rounded) > _INT_TOL * max(1.0, abs(ratio)):
        raise ValueError(
            f"{name}/h must be an integer: {name}={value}, h={h}, ratio={ratio}"
        )
    return int(rounded)


@dataclass(frozen=True)
class Grid:
    """Uniform square-cell grid on the box (0, lx) x (0, ly)."""

    lx: float
    ly: float
    h: float
    nx: int
    ny: int

    @classmethod
    def from_size(cls, lx: float, ly: float, h: float) -> "Grid":
        if lx <= 0.0 or ly <= 0.0:
            raise ValueError(f"domain size must be positive, got lx={lx}, ly={ly}")
        nx = integer_ratio(lx, h, "lx")
        ny = integer_ratio(ly, h, "ly")
        if nx < 3 or ny < 3:
            raise ValueError(f"grid too small: nx={nx}, ny={ny}")
        return cls(lx=float(lx), ly=float(ly), h=float(h), nx=nx, ny=ny)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    @property
    def x(self) -> np.ndarray:
        """1D array of x cell centers, length nx (float64)."""
        return (np.arange(self.nx, dtype=np.float64) + 0.5) * self.h

    @property
    def y(self) -> np.ndarray:
        """1D array of y cell centers, length ny (float64)."""
        return (np.arange(self.ny, dtype=np.float64) + 0.5) * self.h

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        """2D coordinate arrays (X, Y), each of shape (ny, nx), float64."""
        return np.meshgrid(self.x, self.y)

    def face_index(self, y_interface: float) -> int:
        """Number of cell rows below a horizontal interface at y_interface.

        The interface must lie on a grid face (y_interface / h integer).
        Cells with j < result are 'lower', cells with j >= result are 'upper'.
        """
        k = integer_ratio(y_interface, self.h, "y_interface")
        if not 0 < k < self.ny:
            raise ValueError(f"interface y={y_interface} lies outside the domain")
        return k


def cfl_number(c_max: float, dt: float, h: float) -> float:
    """nu = c_max * dt / h."""
    return c_max * dt / h


def check_cfl(c_max: float, dt: float, h: float, limit: float = CFL_LIMIT) -> float:
    """Return nu; raise ValueError if it exceeds the operational limit.

    The step is never silently clamped.
    """
    if c_max <= 0.0 or dt <= 0.0:
        raise ValueError(f"c_max and dt must be positive, got c_max={c_max}, dt={dt}")
    nu = cfl_number(c_max, dt, h)
    if nu > limit * (1.0 + 1e-12):
        raise ValueError(f"CFL violated: nu={nu:.4f} > limit {limit} (dt={dt}, h={h})")
    return nu


def max_stable_dt(c_max: float, h: float, limit: float = CFL_LIMIT) -> float:
    """Largest dt allowed by the operational CFL limit."""
    return limit * h / c_max


def n_steps(t_final: float, dt: float) -> int:
    """Number of time steps N_t = T / dt; must be integral within tolerance."""
    if t_final <= 0.0 or dt <= 0.0:
        raise ValueError(f"t_final and dt must be positive, got {t_final}, {dt}")
    ratio = t_final / dt
    rounded = round(ratio)
    if rounded < 2 or abs(ratio - rounded) > 1e-6 * max(1.0, ratio):
        raise ValueError(f"T/dt must be an integer >= 2: T={t_final}, dt={dt}")
    return int(rounded)