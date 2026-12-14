import numpy as np

from acoustic_waves.grid import Grid
from acoustic_waves.operators import build_coefficients


def _relative_mode_error(cells_per_side, update):
    lx = ly = 1.0
    c0 = 1.0
    h = lx / cells_per_side
    dt = 0.3 * h / c0
    final_time = 0.3
    steps = round(final_time / dt)
    grid = Grid.from_size(lx=lx, ly=ly, h=h)
    X, Y = grid.centers()

    mode_x, mode_y = 1, 2
    mode = np.cos(mode_x * np.pi * X / lx) * np.cos(mode_y * np.pi * Y / ly)
    omega = c0 * np.pi * np.sqrt((mode_x / lx) ** 2 + (mode_y / ly) ** 2)

    fluid = np.ones(grid.shape, dtype=bool)
    c = np.full(grid.shape, c0, dtype=np.float64)
    sigma = np.zeros(grid.shape, dtype=np.float64)
    coef = build_coefficients(c, sigma, fluid, dt, h)

    prev = mode.copy()
    curr = mode * np.cos(omega * dt)
    nxt = np.empty_like(curr)
    for _ in range(steps - 1):
        update(prev, curr, nxt, fluid, coef.a, coef.b, coef.d)
        prev, curr, nxt = curr, nxt, prev

    exact = mode * np.cos(omega * final_time)
    return np.linalg.norm(curr - exact) / np.linalg.norm(exact)


def test_smooth_neumann_mode_converges_at_second_order(update):
    """Verify second-order convergence toward an analytic Neumann mode for both backends."""
    errors = [_relative_mode_error(n, update) for n in (20, 40, 80)]
    refinement_ratios = [errors[i] / errors[i + 1] for i in range(2)]

    assert all(error > 0.0 for error in errors)
    assert all(ratio > 3.5 for ratio in refinement_ratios)
