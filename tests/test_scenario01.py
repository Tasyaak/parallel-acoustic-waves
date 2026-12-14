from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from acoustic_waves.config import (
    PulseConfig,
    ReceiverConfig,
    SpongeConfig,
    load_config,
)
from acoustic_waves.energy import staggered_energy
from acoustic_waves.grid import Grid
from acoustic_waves.model import build_model
from acoustic_waves.solver import create_serial_state


def _small_scenario01(duration):
    base = load_config(Path(__file__).resolve().parents[1] / "configs" / "01_homogeneous.toml")
    cfg = replace(
        base,
        scenario_id="small_scenario01",
        grid=Grid.from_size(lx=240.0, ly=200.0, h=2.0),
        dt=0.0004,
        duration=duration,
        pulse=PulseConfig(x=81.0, y=101.0, radius=16.0, amplitude=1.0),
        sponge=SpongeConfig(width=20.0, sigma_max=180.0),
        receivers=(ReceiverConfig(id="right_near", x=121.0, y=101.0),),
    )
    return build_model(cfg)


def _advance(model, update, record_receiver=False):
    state, coef = create_serial_state(model, dtype=np.float64)
    prev, curr, nxt = state.prev, state.curr, state.next
    j = int(round(model.config.receivers[0].y / model.grid.h - 0.5))
    i = int(round(model.config.receivers[0].x / model.grid.h - 0.5))
    trace = np.empty(model.n_steps + 1, dtype=np.float64) if record_receiver else None
    if trace is not None:
        trace[0] = model.p0[j, i]
        trace[1] = curr[j, i]

    energy = staggered_energy(curr, prev, model.c, model.fluid_mask, model.grid.h, model.dt)
    for step in range(1, model.n_steps):
        update(
            prev,
            curr,
            nxt,
            model.fluid_mask,
            coef.a,
            coef.b,
            coef.d,
        )
        prev, curr, nxt = curr, nxt, prev
        energy = staggered_energy(curr, prev, model.c, model.fluid_mask, model.grid.h, model.dt)
        if trace is not None:
            trace[step + 1] = curr[j, i]
    return trace, energy


def test_scenario01_receiver_peak_arrives_at_expected_travel_time(update):
    """Check that the pulse travels 40 m to a receiver at the configured sound speed."""
    model = _small_scenario01(duration=0.056)
    trace, _ = _advance(model, update, record_receiver=True)

    peak_time = int(np.argmax(np.abs(trace))) * model.dt
    expected_time = 40.0 / model.config.medium.c_upper
    assert peak_time == pytest.approx(expected_time, abs=0.005)


def test_scenario01_sponge_reduces_energy_after_wave_reaches_boundary(update):
    """Verify that the sponge removes substantial energy after the wave reaches the boundary."""
    model = _small_scenario01(duration=0.16)
    state, _ = create_serial_state(model, dtype=np.float64)
    initial_energy = staggered_energy(
        state.curr,
        state.prev,
        model.c,
        model.fluid_mask,
        model.grid.h,
        model.dt,
    )

    _, final_energy = _advance(model, update)

    assert final_energy < 0.8 * initial_energy
