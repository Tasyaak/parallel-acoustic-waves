from pathlib import Path

import numpy as np
import pytest

from acoustic_waves.config import load_config
from acoustic_waves.model import build_model
from acoustic_waves.operators import (
    build_coefficients,
    first_step,
    laplacian,
    neighbor_diff_sum,
    reference_step,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _small_domain(circle: bool = True, h: float = 1.3):
    ny, nx = 24, 32
    x = (np.arange(nx) + 0.5) * h
    y = (np.arange(ny) + 0.5) * h
    X, Y = np.meshgrid(x, y)
    fluid = np.ones((ny, nx), dtype=bool)
    if circle:
        fluid &= (X - 12 * h) ** 2 + (Y - 12 * h) ** 2 > (5 * h) ** 2
    return X, Y, fluid, h


def _naive_sum_diff(p, fluid):
    """Independent loop implementation of the definition in numerical_method.md."""
    ny, nx = p.shape
    out = np.zeros_like(p)
    for j in range(ny):
        for i in range(nx):
            if not fluid[j, i]:
                continue
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                jj, ii = j + dj, i + di
                if 0 <= jj < ny and 0 <= ii < nx and fluid[jj, ii]:
                    out[j, i] += p[jj, ii] - p[j, i]
    return out


def test_matches_naive_loops():
    _, _, fluid, _ = _small_domain()
    assert (~fluid).any()
    rng = np.random.default_rng(1)
    p = np.where(fluid, rng.normal(size=fluid.shape), 0.0)
    assert np.allclose(neighbor_diff_sum(p, fluid), _naive_sum_diff(p, fluid), atol=1e-12)


def test_corner_cell_has_two_neighbors():
    fluid = np.ones((6, 7), dtype=bool)
    p = np.zeros(fluid.shape)
    p[0, 0] = 1.0
    s = neighbor_diff_sum(p, fluid)
    assert s[0, 0] == -2.0
    assert s[0, 1] == 1.0 and s[1, 0] == 1.0
    assert s.sum() == 0.0


def test_solid_values_are_never_read():
    _, _, fluid, h = _small_domain()
    p = np.full(fluid.shape, 3.7)
    p[~fluid] = np.nan  # would poison the result if it were read
    s = laplacian(p, fluid, h)
    assert np.all(np.isfinite(s))
    assert np.all(s == 0.0)  # constant fluid field => zero Laplacian, even at the circle


def test_polynomials_in_the_interior():
    X, Y, fluid, h = _small_domain(circle=False)
    interior = np.zeros(fluid.shape, dtype=bool)
    interior[1:-1, 1:-1] = True
    assert np.allclose(laplacian(X + 2 * Y, fluid, h)[interior], 0.0, atol=1e-9)
    assert np.allclose(laplacian(X**2 + Y**2, fluid, h)[interior], 4.0, atol=1e-9)


def test_symmetric_and_negative_semidefinite():
    _, _, fluid, h = _small_domain()
    rng = np.random.default_rng(2)
    p = np.where(fluid, rng.normal(size=fluid.shape), 0.0)
    q = np.where(fluid, rng.normal(size=fluid.shape), 0.0)
    pLq = np.sum(p * laplacian(q, fluid, h))
    qLp = np.sum(q * laplacian(p, fluid, h))
    assert pLq == pytest.approx(qLp, rel=1e-12)
    assert np.sum(p * laplacian(p, fluid, h)) <= 1e-12


def test_coefficients():
    _, _, fluid, h = _small_domain()
    c = np.where(fluid, 3.0, 0.0)
    dt = 0.1

    coef0 = build_coefficients(c, np.zeros_like(c), fluid, dt, h)
    assert np.all(coef0.a[fluid] == 2.0)
    assert np.all(coef0.b[fluid] == -1.0)
    assert np.allclose(coef0.d[fluid], dt**2 * 9.0 / h**2)
    for arr in (coef0.a, coef0.b, coef0.d):
        assert np.all(arr[~fluid] == 0.0)

    sigma = np.where(fluid, 5.0, 0.0)
    coef = build_coefficients(c, sigma, fluid, dt, h)
    s = 5.0 * dt
    assert np.allclose(coef.a[fluid], 2 / (1 + s))
    assert np.allclose(coef.b[fluid], -(1 - s) / (1 + s))
    assert np.allclose(coef.d[fluid], dt**2 * 9.0 / (h**2 * (1 + s)))


def test_first_step_of_constant_field_is_constant():
    _, _, fluid, h = _small_domain()
    c = np.where(fluid, 2.0, 0.0)
    p0 = np.where(fluid, 1.0, 0.0)
    p1 = first_step(p0, c, fluid, 0.1, h)
    assert np.array_equal(p1, p0)


def test_weighted_mass_conserved_in_closed_lossless_domain():
    """Sum(p / c^2) is exactly conserved when sigma = 0 (rigid walls + box closure).

    Holds for variable c, so it checks the circle, the box edges and a layered medium.
    """
    _, Y, fluid, h = _small_domain()
    c = np.where(Y < 10.0, 2.0, 1.0)
    c[~fluid] = 0.0
    dt = 0.2  # nu = 0.4
    coef = build_coefficients(c, np.zeros_like(c), fluid, dt, h)

    rng = np.random.default_rng(0)
    p0 = np.where(fluid, rng.random(fluid.shape), 0.0)
    w = np.zeros_like(c)
    w[fluid] = 1.0 / c[fluid] ** 2
    m0 = np.sum(w * p0)

    prev, cur = p0, first_step(p0, c, fluid, dt, h)
    assert np.sum(w * cur) == pytest.approx(m0, rel=1e-12)
    for _ in range(200):
        prev, cur = cur, reference_step(cur, prev, coef, fluid)
    assert np.all(np.isfinite(cur))
    assert np.sum(w * cur) == pytest.approx(m0, rel=1e-9)


def test_dtype_is_preserved():
    _, _, fluid, h = _small_domain()
    c = np.where(fluid, 2.0, 0.0)
    coef = build_coefficients(c, np.zeros_like(c), fluid, 0.1, h, dtype=np.float32)
    p0 = np.where(fluid, 1.0, 0.0).astype(np.float32)
    p1 = first_step(p0, c, fluid, 0.1, h)
    p2 = reference_step(p1, p0, coef, fluid)
    assert neighbor_diff_sum(p0, fluid).dtype == np.float32
    assert p1.dtype == np.float32
    assert p2.dtype == np.float32


def test_real_scenario_first_steps():
    m = build_model(load_config(CONFIG_DIR / "04_layered_circle.toml"))
    fluid, h = m.fluid_mask, m.grid.h
    coef = build_coefficients(m.c, m.sigma, fluid, m.dt, h)
    p1 = first_step(m.p0, m.c, fluid, m.dt, h)
    p2 = reference_step(p1, m.p0, coef, fluid)
    for p in (p1, p2):
        assert np.all(np.isfinite(p))
        assert np.all(p[~fluid] == 0.0)
    X, Y = m.grid.centers()
    r = np.hypot(X - 850.0, Y - 750.0)
    assert np.any(p2 != 0.0)
    assert np.all(p2[r > 80.0 + 3 * h] == 0.0)  # stencil has radius 1 cell per step