import numpy as np
import pytest

from acoustic_waves.energy import damping_energy_loss, staggered_energy
from acoustic_waves.operators import build_coefficients
from acoustic_waves.solver import initialize_first_step


def _case(sigma_value):
    ny, nx = 18, 22
    rng = np.random.default_rng(42)
    fluid = np.ones((ny, nx), dtype=bool)
    yy, xx = np.ogrid[:ny, :nx]
    fluid[(xx - 11) ** 2 + (yy - 9) ** 2 <= 9] = False

    c = np.where(fluid, 1.0, 0.0)
    sigma = np.where(fluid, sigma_value, 0.0)
    p0 = np.where(fluid, rng.normal(size=(ny, nx)), 0.0)
    h = 1.0
    dt = 0.3
    p1 = initialize_first_step(p0, c, fluid, dt, h)
    coef = build_coefficients(c, sigma, fluid, dt, h)
    return p0, p1, c, sigma, fluid, coef, h, dt


def _step(prev, curr, fluid, coef, update):
    nxt = np.empty_like(curr)
    update(prev, curr, nxt, fluid, coef.a, coef.b, coef.d)
    return nxt


def test_staggered_energy_is_conserved_in_closed_lossless_domain(update):
    """Check that either backend conserves discrete energy in an undamped masked domain."""
    p0, p1, c, sigma, fluid, coef, h, dt = _case(0.0)
    assert np.all(sigma == 0.0)
    energy = staggered_energy(p1, p0, c, fluid, h, dt)
    prev, curr = p0, p1

    for _ in range(40):
        nxt = _step(prev, curr, fluid, coef, update)
        next_energy = staggered_energy(nxt, curr, c, fluid, h, dt)
        assert next_energy == pytest.approx(energy, rel=2e-12, abs=2e-12)
        assert np.isfinite(next_energy)
        prev, curr = curr, nxt
        energy = next_energy


def test_damped_energy_decreases_by_the_discrete_dissipation(update):
    """Check that either backend loses exactly the energy predicted by discrete damping."""
    p0, p1, c, sigma, fluid, coef, h, dt = _case(0.4)
    prev, curr = p0, p1

    for _ in range(40):
        nxt = _step(prev, curr, fluid, coef, update)
        old_energy = staggered_energy(curr, prev, c, fluid, h, dt)
        new_energy = staggered_energy(nxt, curr, c, fluid, h, dt)
        loss = damping_energy_loss(nxt, prev, c, sigma, fluid, h, dt)

        assert loss >= 0.0
        assert new_energy - old_energy == pytest.approx(-loss, rel=2e-11, abs=2e-12)
        assert new_energy <= old_energy + 2e-12
        prev, curr = curr, nxt


def test_energy_rejects_nonpositive_spacing():
    p = np.ones((2, 2))
    fluid = np.ones((2, 2), dtype=bool)
    c = np.ones((2, 2))
    with pytest.raises(ValueError, match="positive"):
        staggered_energy(p, p, c, fluid, h=0.0, dt=0.1)
