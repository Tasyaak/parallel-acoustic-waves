from dataclasses import replace
from pathlib import Path

import numpy as np

from acoustic_waves.config import ObstacleConfig, PulseConfig, SpongeConfig, load_config
from acoustic_waves.grid import Grid
from acoustic_waves.model import build_model
from acoustic_waves.solver import create_serial_state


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
