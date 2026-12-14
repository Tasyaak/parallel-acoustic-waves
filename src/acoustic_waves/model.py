"""Static model arrays built from a Config: mask, sound speed, sponge, initial pulse.

All arrays have shape (ny, nx), index [j, i], and are float64 (the solver casts to
the configured output dtype). Solid cells hold exactly 0 in c, sigma and p0 as a
storage convention only; they are never used in the physics.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from acoustic_waves.config import (
    Config,
    MediumConfig,
    ObstacleConfig,
    PulseConfig,
    SpongeConfig,
)
from acoustic_waves.grid import Grid, check_cfl, n_steps


@dataclass(frozen=True, eq=False)
class Model:
    config: Config
    grid: Grid
    fluid_mask: np.ndarray  # bool, True in acoustic fluid
    c: np.ndarray  # sound speed [m/s], 0 in solid
    sigma: np.ndarray  # sponge damping rate [1/s], 0 in solid
    p0: np.ndarray  # initial pressure [Pa], 0 in solid
    c_max: float  # max over fluid cells only
    dt: float
    nu: float  # CFL number c_max * dt / h
    n_steps: int  # N_t = T / dt


def build_fluid_mask(grid: Grid, obstacles: tuple[ObstacleConfig, ...]) -> np.ndarray:
    """A cell is solid if its center satisfies (x-xc)^2 + (y-yc)^2 <= R^2."""
    X, Y = grid.centers()
    fluid = np.ones(grid.shape, dtype=bool)
    for ob in obstacles:
        fluid &= (X - ob.x) ** 2 + (Y - ob.y) ** 2 > ob.radius**2
    return fluid


def build_sound_speed(grid: Grid, medium: MediumConfig, fluid: np.ndarray) -> np.ndarray:
    c = np.empty(grid.shape, dtype=np.float64)
    if medium.interface_y is None:
        c[:] = medium.c_lower
    else:
        k = grid.face_index(medium.interface_y)  # rows j < k are the lower layer
        c[:k, :] = medium.c_lower
        c[k:, :] = medium.c_upper
    c[~fluid] = 0.0
    return c


def build_sponge(grid: Grid, sponge: SpongeConfig, fluid: np.ndarray) -> np.ndarray:
    """sigma = smax * [max(0, 1-dx/w)^2 + max(0, 1-dy/w)^2], dx, dy = distance to edge."""
    if sponge.width == 0.0 or sponge.sigma_max == 0.0:
        return np.zeros(grid.shape, dtype=np.float64)
    dx = np.minimum(grid.x, grid.lx - grid.x)
    dy = np.minimum(grid.y, grid.ly - grid.y)
    fx = np.maximum(0.0, 1.0 - dx / sponge.width) ** 2
    fy = np.maximum(0.0, 1.0 - dy / sponge.width) ** 2
    sigma = sponge.sigma_max * (fy[:, None] + fx[None, :])
    sigma[~fluid] = 0.0
    return sigma


def build_initial_pressure(grid: Grid, pulse: PulseConfig, fluid: np.ndarray) -> np.ndarray:
    """p0 = P0 cos^4(pi r / (2a)) for r < a, else 0, sampled at cell centers."""
    X, Y = grid.centers()
    r = np.hypot(X - pulse.x, Y - pulse.y)
    p0 = np.zeros(grid.shape, dtype=np.float64)
    inside = r < pulse.radius
    p0[inside] = pulse.amplitude * np.cos(np.pi * r[inside] / (2.0 * pulse.radius)) ** 4
    p0[~fluid] = 0.0
    return p0


def build_model(cfg: Config) -> Model:
    """Build all static arrays and check CFL and the step count (no silent clamping)."""
    grid = cfg.grid
    fluid = build_fluid_mask(grid, cfg.obstacles)
    c = build_sound_speed(grid, cfg.medium, fluid)
    sigma = build_sponge(grid, cfg.sponge, fluid)
    p0 = build_initial_pressure(grid, cfg.pulse, fluid)

    c_max = float(c[fluid].max())  # fluid cells only, never the stored zeros
    nu = check_cfl(c_max, cfg.dt, grid.h)
    nt = n_steps(cfg.duration, cfg.dt)

    return Model(
        config=cfg,
        grid=grid,
        fluid_mask=fluid,
        c=c,
        sigma=sigma,
        p0=p0,
        c_max=c_max,
        dt=cfg.dt,
        nu=nu,
        n_steps=nt,
    )