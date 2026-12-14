from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numba import config, get_num_threads, set_num_threads

import acoustic_waves.solver as solver
from acoustic_waves.config import ObstacleConfig, PulseConfig, SpongeConfig, load_config
from acoustic_waves.grid import Grid
from acoustic_waves.model import build_model
from acoustic_waves.operators import build_coefficients, reference_step

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(autouse=True)
def restore_threads():
    original = get_num_threads()
    set_num_threads(min(4, config.NUMBA_NUM_THREADS))
    try:
        yield
    finally:
        set_num_threads(original)


@pytest.fixture
def small_model():
    base = load_config(CONFIG_DIR / "03_homogeneous_circle.toml")
    return build_model(
        replace(
            base,
            grid=Grid.from_size(lx=240.0, ly=200.0, h=2.0),
            duration=0.08,
            pulse=PulseConfig(x=81.0, y=100.0, radius=8.0, amplitude=1.0),
            sponge=SpongeConfig(width=20.0, sigma_max=180.0),
            obstacles=(ObstacleConfig(id="disk", x=121.0, y=100.0, radius=12.0),),
            receivers=(),
        )
    )


def _case(dtype):
    rng = np.random.default_rng(2026)
    shape = (31, 43)
    yy, xx = np.indices(shape)
    fluid = rng.random(shape) > 0.12
    fluid[(xx - 24) ** 2 + (yy - 12) ** 2 <= 16] = False
    c = np.where(fluid, np.where(yy < 11, 1.6, 1.0), 0.0).astype(dtype)
    sigma = (0.3 * rng.random(shape)).astype(dtype)
    coef = build_coefficients(c, sigma, fluid, dt=0.2, h=1.0, dtype=dtype)
    prev = np.where(fluid, rng.normal(size=shape), 0.0).astype(dtype)
    curr = np.where(fluid, rng.normal(size=shape), 0.0).astype(dtype)
    return prev, curr, fluid, coef


def _assert_close(actual, expected, dtype):
    tolerance = 1e-5 if dtype is np.float32 else 1e-11
    scale = max(1.0, float(np.max(np.abs(expected))))
    assert np.max(np.abs(actual - expected)) <= tolerance * scale


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("threads", [1, 2, 4])
def test_one_step_matches_serial_and_numpy_without_mutation(dtype, threads):
    """Compare a parallel step with serial and NumPy across threads without changing inputs."""
    if threads > config.NUMBA_NUM_THREADS:
        pytest.skip(f"Numba maximum is {config.NUMBA_NUM_THREADS}, cannot use {threads}")
    set_num_threads(threads)
    prev, curr, fluid, coef = _case(dtype)
    inputs = (prev, curr, fluid, coef.a, coef.b, coef.d)
    copies = [array.copy() for array in inputs]
    actual = np.full_like(curr, np.nan)
    serial = np.empty_like(curr)
    solver.parallel_update(prev, curr, actual, fluid, coef.a, coef.b, coef.d)
    solver.serial_update(prev, curr, serial, fluid, coef.a, coef.b, coef.d)
    reference = reference_step(curr, prev, coef, fluid)
    _assert_close(actual, serial, dtype)
    _assert_close(actual, reference, dtype)
    assert actual.dtype == dtype
    assert np.all(actual[~fluid] == 0)
    for array, copy in zip(inputs, copies, strict=True):
        assert np.array_equal(array, copy)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_many_steps_and_checkpoints_match_independent_reference(dtype):
    """Detect accumulated stepping or buffer-rotation errors over 75 updates in both dtypes."""
    prev, curr, fluid, coef = _case(dtype)
    serial_prev, serial_curr = prev.copy(), curr.copy()
    reference_prev, reference_curr = prev.copy(), curr.copy()
    nxt, serial_next = np.empty_like(curr), np.empty_like(curr)
    for step in range(75):
        solver.parallel_update(prev, curr, nxt, fluid, coef.a, coef.b, coef.d)
        solver.serial_update(serial_prev, serial_curr, serial_next, fluid, coef.a, coef.b, coef.d)
        reference_next = reference_step(reference_curr, reference_prev, coef, fluid)
        prev, curr, nxt = curr, nxt, prev
        serial_prev, serial_curr, serial_next = serial_curr, serial_next, serial_prev
        reference_prev, reference_curr = reference_curr, reference_next
        if step in (0, 1, 24, 49, 74):
            for actual, serial, reference in zip(
                (prev, curr),
                (serial_prev, serial_curr),
                (reference_prev, reference_curr),
                strict=True,
            ):
                _assert_close(actual, serial, dtype)
                _assert_close(actual, reference, dtype)
        assert np.isfinite(curr).all()
        assert np.all(curr[~fluid] == 0)


def test_boundaries_flat_face_corner_and_isolated_cell():
    """Check constant preservation and zero-flux boundaries at faces, corners and isolated cells."""
    fluid = np.ones((9, 13), dtype=bool)
    fluid[:, 8:] = False
    fluid[3:6, 3:6] = False
    fluid[4, 4] = True
    c = fluid.astype(np.float64)
    coef = build_coefficients(c, np.zeros_like(c), fluid, dt=0.3, h=1.0)
    for value in (0.0, 2.0):
        curr = np.where(fluid, value, np.nan)
        nxt = np.empty_like(curr)
        solver.parallel_update(curr, curr, nxt, fluid, coef.a, coef.b, coef.d)
        assert np.allclose(nxt[fluid], value, atol=1e-14, rtol=0)
        assert np.all(nxt[~fluid] == 0)

    curr = np.arange(fluid.size, dtype=np.float64).reshape(fluid.shape)
    prev = curr.copy()
    nxt = np.empty_like(curr)
    solver.parallel_update(prev, curr, nxt, fluid, coef.a, coef.b, coef.d)
    assert nxt[4, 4] == curr[4, 4]
    # Equal-pressure ghosts omit the solid face and both exterior faces at the corner.
    assert nxt[2, 7] == pytest.approx(
        curr[2, 7] + 0.09 * (curr[1, 7] + curr[3, 7] + curr[2, 6] - 3 * curr[2, 7])
    )
    assert nxt[0, 0] == pytest.approx(
        curr[0, 0] + 0.09 * (curr[1, 0] + curr[0, 1] - 2 * curr[0, 0])
    )


@pytest.mark.parametrize("sentinel", [1e30, np.nan])
def test_solid_input_sentinels_are_never_read(sentinel):
    """Ensure large or NaN pressures stored in solid cells cannot affect fluid updates."""
    prev, curr, fluid, coef = _case(np.float64)
    expected = np.empty_like(curr)
    solver.parallel_update(prev, curr, expected, fluid, coef.a, coef.b, coef.d)
    prev[~fluid] = sentinel
    curr[~fluid] = sentinel
    actual = np.empty_like(curr)
    solver.parallel_update(prev, curr, actual, fluid, coef.a, coef.b, coef.d)
    assert np.isfinite(actual).all()
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_runner_levels_layout_ownership_and_repeated_runs(small_model, dtype):
    """Check time-level counting, buffer ownership/layout, model nonmutation and repeatability."""
    model = small_model
    static = (model.p0, model.c, model.sigma, model.fluid_mask)
    copies = [array.copy() for array in static]
    initial, _ = solver.create_serial_state(model, dtype)
    for count in (0, 1, 2, 75):
        expected = solver.run_serial(model, count, dtype)
        actual = solver.run_parallel(model, count, dtype, threads=1)
        for field, reference in zip(actual, expected, strict=True):
            _assert_close(field, reference, dtype)
            assert field.dtype == dtype
            assert field.shape == model.grid.shape
            assert field.flags.c_contiguous
            assert np.all(field[~model.fluid_mask] == 0)
            assert not any(np.shares_memory(field, array) for array in static)
        assert not np.shares_memory(*actual)
        if count == 0:
            assert np.array_equal(actual[0], initial.prev)
            assert np.array_equal(actual[1], initial.curr)
        if count == 1:
            assert np.array_equal(actual[0], initial.curr)
    for _ in range(3):
        repeated = solver.run_parallel(model, 75, dtype)
        for field, reference in zip(repeated, actual, strict=True):
            _assert_close(field, reference, dtype)
    for array, copy in zip(static, copies, strict=True):
        assert np.array_equal(array, copy)


def test_supplied_layered_circle_backend_and_precision_agreement():
    """Check backend and float32/float64 agreement on the supplied layered-circle scenario."""
    model = build_model(load_config(CONFIG_DIR / "04_layered_circle.toml"))
    reference = solver.run_parallel(model, 100, np.float64)
    single = solver.run_parallel(model, 100, np.float32)
    serial = solver.run_serial(model, 100, np.float64)
    for p64, p32, p_serial in zip(reference, single, serial, strict=True):
        _assert_close(p64, p_serial, np.float64)
        _assert_close(p32.astype(np.float64), p64, np.float32)


@pytest.mark.parametrize("steps", [-1, 1.5, True, np.bool_(False), "2"])
def test_invalid_steps_are_rejected_before_setup(monkeypatch, steps):
    """Reject negative or noninteger recurrence counts before allocating solver state."""
    def unexpected_setup(*args):
        pytest.fail("invalid steps reached allocation")

    monkeypatch.setattr(solver, "create_serial_state", unexpected_setup)
    with pytest.raises(ValueError, match="recurrence_steps"):
        solver.run_parallel(None, steps)


@pytest.mark.parametrize(
    "threads", [0, -1, 1.5, True, np.bool_(True), "2", config.NUMBA_NUM_THREADS + 1]
)
def test_invalid_threads_are_rejected_before_setup(monkeypatch, threads):
    """Reject invalid or unavailable thread counts before setup without changing threads."""
    def unexpected_setup(*args):
        pytest.fail("invalid threads reached allocation")

    original = get_num_threads()
    monkeypatch.setattr(solver, "create_serial_state", unexpected_setup)
    with pytest.raises(ValueError, match="threads"):
        solver.run_parallel(None, 0, threads=threads)
    assert get_num_threads() == original


def test_threads_are_effective_and_restored_after_success_and_failure(monkeypatch, small_model):
    """Verify requested threads take effect and the caller's setting survives success and errors."""
    original = get_num_threads()
    observed = []
    update = solver.parallel_update

    def observe(*args):
        observed.append(get_num_threads())
        update(*args)

    monkeypatch.setattr(solver, "parallel_update", observe)
    solver.run_parallel(small_model, np.int64(2), threads=np.int64(1))
    assert observed == [1, 1]
    assert get_num_threads() == original
    observed.clear()
    solver.run_parallel(small_model, 1)
    assert observed == [original]

    def fail(*args):
        assert get_num_threads() == 1
        raise RuntimeError("stepping failed")

    monkeypatch.setattr(solver, "parallel_update", fail)
    with pytest.raises(RuntimeError, match="stepping failed"):
        solver.run_parallel(small_model, 1, threads=1)
    assert get_num_threads() == original
    with pytest.raises(ValueError, match="dtype"):
        solver.run_parallel(small_model, 1, dtype="int32", threads=1)
    assert get_num_threads() == original
