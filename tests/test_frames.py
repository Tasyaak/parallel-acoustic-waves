from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numba import get_num_threads

import acoustic_waves.solver as solver
from acoustic_waves.config import load_config
from acoustic_waves.grid import Grid
from acoustic_waves.model import build_model
from examples.iterate_frames import main as frames_main

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def frame_model():
    config = load_config(CONFIG_DIR / "04_layered_circle.toml")
    return build_model(
        replace(
            config,
            grid=Grid.from_size(2000.0, 1500.0, 20.0),
            dt=0.004,
            duration=0.08,
        )
    )


@pytest.mark.parametrize("backend", ["serial", "parallel"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "steps,stride,expected_steps",
    [
        (0, 10, [0, 1]),
        (1, 10, [0, 2]),
        (2, 1, [0, 1, 2, 3]),
        (12, 5, [0, 5, 10, 13]),
    ],
)
def test_frames_have_correct_times_values_and_independent_storage(
    frame_model,
    backend,
    dtype,
    steps,
    stride,
    expected_steps,
):
    """Check initial/final frame inclusion, pressure levels and safe ownership for animators."""
    threads = 1 if backend == "parallel" else None
    frames = list(solver.iter_frames(frame_model, steps, dtype, backend, threads, stride))
    assert [step for step, _, _ in frames] == expected_steps
    for index, (step, time_s, pressure) in enumerate(frames):
        if step == 0:
            expected = frame_model.p0.astype(dtype)
        else:
            _, expected = solver.run_serial(frame_model, step - 1, dtype)
        assert time_s == pytest.approx(step * frame_model.dt)
        tolerance = 1e-5 if dtype is np.float32 else 1e-11
        assert np.allclose(pressure, expected, rtol=tolerance, atol=tolerance)
        assert pressure.dtype == dtype
        assert pressure.flags.c_contiguous
        assert np.all(pressure[~frame_model.fluid_mask] == 0)
        assert not np.shares_memory(pressure, frame_model.p0)
        assert all(not np.shares_memory(pressure, other[2]) for other in frames[:index])


def test_frame_iterator_restores_threads_before_yield_and_on_errors(frame_model, monkeypatch):
    """Ensure pausing, closing or failing during frame generation leaves caller threads intact."""
    original = get_num_threads()
    observed = []
    update = solver.parallel_update

    def observe(*args):
        observed.append(get_num_threads())
        update(*args)

    monkeypatch.setattr(solver, "parallel_update", observe)
    frames = solver.iter_frames(frame_model, 12, threads=1, snapshot_stride=5)
    initial = next(frames)[2]
    initial_copy = initial.copy()
    assert get_num_threads() == original
    assert next(frames)[0] == 5
    assert observed == [1] * 4
    assert get_num_threads() == original
    frames.close()
    assert get_num_threads() == original
    assert np.array_equal(initial, initial_copy)

    def fail(*args):
        raise RuntimeError("frame update failed")

    monkeypatch.setattr(solver, "parallel_update", fail)
    frames = solver.iter_frames(frame_model, 12, threads=1, snapshot_stride=5)
    next(frames)
    with pytest.raises(RuntimeError, match="frame update failed"):
        next(frames)
    assert get_num_threads() == original


def test_frame_defaults_follow_scenario_duration_and_stride(frame_model):
    """Use the scenario's full duration and snapshot stride when no overrides are supplied."""
    frames = list(solver.iter_frames(frame_model, backend="serial"))
    assert [step for step, _, _ in frames] == [0, 10, 20]
    assert frames[-1][1] == pytest.approx(frame_model.config.duration)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"recurrence_steps": -1},
        {"snapshot_stride": 0},
        {"snapshot_stride": True},
        {"backend": "unknown"},
        {"threads": 0},
        {"backend": "serial", "threads": 1},
    ],
)
def test_frame_iterator_rejects_invalid_requests(frame_model, kwargs):
    """Reject invalid backend, recurrence, thread or frame-stride settings."""
    with pytest.raises(ValueError):
        next(solver.iter_frames(frame_model, **kwargs))


@pytest.mark.parametrize(
    "scenario_name",
    [
        "01_homogeneous",
        "02_layered",
        "03_homogeneous_circle",
        "04_layered_circle",
    ],
)
def test_frame_example_runs_for_each_scenario_without_saving(
    scenario_name,
    tmp_path,
    monkeypatch,
    capsys,
):
    """Show that every supplied scenario can supply animation frames without making media/files."""
    monkeypatch.chdir(tmp_path)
    frames_main(
        [
            "--config",
            str(CONFIG_DIR / f"{scenario_name}.toml"),
            "--backend",
            "parallel",
            "--threads",
            "1",
            "--steps",
            "2",
            "--stride",
            "2",
        ]
    )
    output = capsys.readouterr().out
    assert f"scenario={scenario_name}" in output
    assert "frames=3 shape=(750, 1000) final_step=3 final_time_s=0.0012" in output
    assert "finite=True solid_zero=True" in output
    assert list(tmp_path.iterdir()) == []
