import numpy as np
import pytest

from acoustic_waves.energy import staggered_energy
from acoustic_waves.grid import Grid, check_cfl
from acoustic_waves.operators import build_coefficients
from acoustic_waves.solver import initialize_first_step


def test_high_frequency_mode_remains_stable_at_operational_cfl_limit(update):
    """Check bounded pressure and conserved energy at CFL 0.65 for both backends."""
    grid = Grid.from_size(lx=40.0, ly=32.0, h=1.0)
    h = grid.h
    c0 = 1.0
    dt = 0.65 * h / c0
    assert check_cfl(c0, dt, h) == pytest.approx(0.65)

    X, Y = grid.centers()
    mode = np.cos((grid.nx - 1) * np.pi * X / grid.lx) * np.cos(
        (grid.ny - 1) * np.pi * Y / grid.ly
    )
    fluid = np.ones(grid.shape, dtype=bool)
    c = np.full(grid.shape, c0, dtype=np.float64)
    sigma = np.zeros(grid.shape, dtype=np.float64)
    prev = mode
    curr = initialize_first_step(prev, c, fluid, dt, h)
    coef = build_coefficients(c, sigma, fluid, dt, h)
    initial_energy = staggered_energy(curr, prev, c, fluid, h, dt)
    nxt = np.empty_like(curr)

    for _ in range(500):
        update(prev, curr, nxt, fluid, coef.a, coef.b, coef.d)
        prev, curr, nxt = curr, nxt, prev

    final_energy = staggered_energy(curr, prev, c, fluid, h, dt)
    assert np.isfinite(curr).all()
    assert np.max(np.abs(curr)) < 2.0
    assert final_energy == pytest.approx(initial_energy, rel=2e-10, abs=2e-10)
