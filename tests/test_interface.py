import numpy as np
import pytest

from acoustic_waves.grid import Grid
from acoustic_waves.operators import build_coefficients
from acoustic_waves.solver import initialize_first_step


def _plane_wave_traces(update):
    grid = Grid.from_size(lx=6.0, ly=1500.0, h=2.0)
    h = grid.h
    dt = 0.0004
    interface_y = 600.0
    fluid = np.ones(grid.shape, dtype=bool)

    y = grid.y[:, None]
    c = np.where(y < interface_y, 2500.0, 1500.0)
    c = np.broadcast_to(c, grid.shape).copy()
    sigma = np.zeros(grid.shape, dtype=np.float64)

    pulse_center = 901.0
    pulse_radius = 50.0
    distance = np.abs(grid.y - pulse_center)
    profile = np.zeros_like(distance)
    inside = distance < pulse_radius
    profile[inside] = np.cos(np.pi * distance[inside] / (2 * pulse_radius)) ** 4
    p0 = np.broadcast_to(profile[:, None], grid.shape).copy()
    p1 = initialize_first_step(p0, c, fluid, dt, h)
    coef = build_coefficients(c, sigma, fluid, dt, h)

    upper_probe_y = 701.0
    lower_probe_y = 501.0
    upper_j = int(round(upper_probe_y / h - 0.5))
    lower_j = int(round(lower_probe_y / h - 0.5))
    upper_trace = [p0[upper_j, 0], p1[upper_j, 0]]
    lower_trace = [p0[lower_j, 0], p1[lower_j, 0]]

    prev, curr = p0, p1
    nxt = np.empty_like(p0)
    updates = round(0.34 / dt) - 1
    for _ in range(updates):
        update(prev, curr, nxt, fluid, coef.a, coef.b, coef.d)
        prev, curr, nxt = curr, nxt, prev
        upper_trace.append(curr[upper_j, 0])
        lower_trace.append(curr[lower_j, 0])

    return np.arange(len(upper_trace)) * dt, np.asarray(upper_trace), np.asarray(lower_trace)


def _window_signed_peak(times, trace, center, half_width=0.02):
    window = np.abs(times - center) <= half_width
    assert np.any(window)
    indices = np.flatnonzero(window)
    peak_index = indices[int(np.argmax(np.abs(trace[indices])))]
    return float(trace[peak_index])


def test_normal_incidence_interface_reflection_and_transmission(update):
    """Check signed planar reflection/transmission coefficients against theory."""
    times, upper, lower = _plane_wave_traces(update)
    c1, c2 = 1500.0, 2500.0
    interface_y = 600.0
    source_y = 901.0
    upper_probe_y = 701.0
    lower_probe_y = 501.0

    incident_time = (source_y - upper_probe_y) / c1
    reflected_time = (source_y - interface_y + upper_probe_y - interface_y) / c1
    transmitted_time = (
        (source_y - interface_y) / c1 + (interface_y - lower_probe_y) / c2
    )
    incident = _window_signed_peak(times, upper, incident_time)
    reflected = _window_signed_peak(times, upper, reflected_time)
    transmitted = _window_signed_peak(times, lower, transmitted_time)

    reflection_coefficient = reflected / incident
    transmission_coefficient = transmitted / incident
    assert incident > 0.0
    assert reflection_coefficient == pytest.approx((c2 - c1) / (c2 + c1), rel=0.05)
    assert transmission_coefficient == pytest.approx(2 * c2 / (c1 + c2), rel=0.05)
