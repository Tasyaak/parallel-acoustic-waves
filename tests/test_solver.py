from pathlib import Path

import numpy as np
import pytest

from acoustic_waves.config import load_config
from acoustic_waves.model import build_model
from acoustic_waves.operators import build_coefficients, first_step, reference_step
from acoustic_waves.solver import (
    create_serial_state,
    initialize_first_step,
    run_serial,
    serial_update,
)

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_serial_initial_step_matches_reference(dtype):
    model = build_model(load_config(CONFIG_DIR / "03_homogeneous_circle.toml"))
    c = model.c.astype(dtype)
    p0 = model.p0.astype(dtype)

    actual = initialize_first_step(p0, c, model.fluid_mask, model.dt, model.grid.h)
    expected = first_step(p0, c, model.fluid_mask, model.dt, model.grid.h)

    tolerance = 1e-5 if dtype is np.float32 else 1e-12
    assert np.allclose(actual, expected, rtol=tolerance, atol=tolerance)
    assert actual.dtype == dtype
    assert np.array_equal(actual[~model.fluid_mask], np.zeros_like(actual[~model.fluid_mask]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_serial_updates_match_reference(dtype):
    model = build_model(load_config(CONFIG_DIR / "04_layered_circle.toml"))
    state, coef = create_serial_state(model, dtype=dtype)
    prev = state.prev.copy()
    curr = state.curr.copy()
    nxt = state.next.copy()

    reference_coef = build_coefficients(
        model.c,
        model.sigma,
        model.fluid_mask,
        model.dt,
        model.grid.h,
        dtype=dtype,
    )
    reference_prev = prev.copy()
    reference_curr = curr.copy()

    tolerance = 1e-5 if dtype is np.float32 else 1e-11
    for _ in range(20):
        serial_update(
            prev,
            curr,
            nxt,
            model.fluid_mask,
            coef.a,
            coef.b,
            coef.d,
        )
        reference_curr_next = reference_step(
            reference_curr,
            reference_prev,
            reference_coef,
            model.fluid_mask,
        )

        assert np.allclose(nxt, reference_curr_next, rtol=tolerance, atol=tolerance)
        prev, curr, nxt = curr, nxt, prev
        reference_prev, reference_curr = reference_curr, reference_curr_next

    assert np.isfinite(curr).all()
    assert np.array_equal(curr[~model.fluid_mask], np.zeros_like(curr[~model.fluid_mask]))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_run_serial_preserves_state_and_rejects_negative_steps(dtype):
    model = build_model(load_config(CONFIG_DIR / "02_layered.toml"))
    prev, curr = run_serial(model, recurrence_steps=50, dtype=dtype)

    assert prev.dtype == dtype
    assert curr.dtype == dtype
    assert curr.shape == model.grid.shape
    assert np.isfinite(curr).all()
    assert np.array_equal(curr[~model.fluid_mask], np.zeros_like(curr[~model.fluid_mask]))

    with pytest.raises(ValueError, match="recurrence_steps"):
        run_serial(model, recurrence_steps=-1, dtype=dtype)


def test_float32_and_float64_agree_on_layered_circle_scenario():
    model = build_model(load_config(CONFIG_DIR / "04_layered_circle.toml"))
    reference = run_serial(model, recurrence_steps=100, dtype=np.float64)
    single = run_serial(model, recurrence_steps=100, dtype=np.float32)

    scale = max(1.0, float(np.max(np.abs(reference[1]))))
    for p64, p32 in zip(reference, single, strict=True):
        assert np.isfinite(p32).all()
        assert np.max(np.abs(p32.astype(np.float64) - p64)) <= 1e-5 * scale
        assert np.all(p32[~model.fluid_mask] == 0.0)
