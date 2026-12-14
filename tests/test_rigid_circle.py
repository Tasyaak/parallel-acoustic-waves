from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from acoustic_waves.config import ObstacleConfig, PulseConfig, SpongeConfig, load_config
from acoustic_waves.grid import Grid
from acoustic_waves.model import build_model
from acoustic_waves.operators import build_coefficients
from acoustic_waves.solver import create_serial_state, initialize_first_step


def _flat_wall_reflection_trace(update):
    grid = Grid.from_size(lx=1400.0, ly=20.0, h=2.0)
    h = grid.h
    dt = 0.0004
    wall_x = 1000.0
    fluid = np.broadcast_to(grid.x[None, :] < wall_x, grid.shape).copy()
    c = np.full(grid.shape, 1500.0, dtype=np.float64)
    c[~fluid] = 0.0
    sigma = np.zeros(grid.shape, dtype=np.float64)

    source_x = 401.0
    pulse_radius = 50.0
    distance = np.abs(grid.x - source_x)
    profile = np.zeros_like(distance)
    inside = distance < pulse_radius
    profile[inside] = np.cos(np.pi * distance[inside] / (2 * pulse_radius)) ** 4
    p0 = np.broadcast_to(profile[None, :], grid.shape).copy()
    p1 = initialize_first_step(p0, c, fluid, dt, h)
    coef = build_coefficients(c, sigma, fluid, dt, h)

    probe_x = 701.0
    probe_i = int(round(probe_x / h - 0.5))
    trace = [p0[0, probe_i], p1[0, probe_i]]
    prev, curr = p0, p1
    nxt = np.empty_like(p0)
    for _ in range(round(0.66 / dt) - 1):
        update(prev, curr, nxt, fluid, coef.a, coef.b, coef.d)
        prev, curr, nxt = curr, nxt, prev
        trace.append(curr[0, probe_i])

    assert np.all(curr[~fluid] == 0.0)
    return np.arange(len(trace)) * dt, np.asarray(trace)


def _signed_window_peak(times, trace, center, half_width):
    indices = np.flatnonzero(np.abs(times - center) <= half_width)
    assert indices.size
    peak_index = indices[int(np.argmax(np.abs(trace[indices])))]
    return float(trace[peak_index])


def test_flat_rigid_wall_reflection_is_positive_unit_amplitude(update):
    """A planar zero-flux wall reflects a normally incident pressure pulse with +1 sign."""
    times, trace = _flat_wall_reflection_trace(update)
    c = 1500.0
    source_x, probe_x, wall_x = 401.0, 701.0, 1000.0
    incident_time = (probe_x - source_x) / c
    reflected_time = ((wall_x - source_x) + (wall_x - probe_x)) / c
    half_width = 50.0 / c + 2 * 0.0004

    incident = _signed_window_peak(times, trace, incident_time, half_width)
    reflected = _signed_window_peak(times, trace, reflected_time, half_width)

    assert incident > 0.0
    assert reflected > 0.0
    assert reflected / incident == pytest.approx(1.0, rel=0.05)


def test_circle_mask_and_pressure_remain_symmetric_without_solid_leakage(update):
    """Check that both backends preserve circle symmetry and keep solid pressure exactly zero."""
    base = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "03_homogeneous_circle.toml"
    )
    config = replace(
        base,
        scenario_id="small_homogeneous_circle",
        grid=Grid.from_size(lx=240.0, ly=200.0, h=2.0),
        dt=0.0004,
        duration=0.04,
        pulse=PulseConfig(x=81.0, y=100.0, radius=8.0, amplitude=1.0),
        sponge=SpongeConfig(width=20.0, sigma_max=180.0),
        obstacles=(ObstacleConfig(id="disk", x=121.0, y=100.0, radius=12.0),),
        receivers=(),
    )
    model = build_model(config)
    fluid = model.fluid_mask
    state, coef = create_serial_state(model, dtype=np.float64)
    prev, curr, nxt = state.prev, state.curr, state.next

    assert np.array_equal(fluid, fluid[::-1, :])
    assert np.array_equal(model.p0, model.p0[::-1, :])
    assert np.all(curr[~fluid] == 0.0)

    for _ in range(model.n_steps - 1):
        update(prev, curr, nxt, fluid, coef.a, coef.b, coef.d)
        assert np.all(nxt[~fluid] == 0.0)
        assert np.allclose(nxt, nxt[::-1, :], rtol=1e-12, atol=1e-12)
        prev, curr, nxt = curr, nxt, prev
