import json
from pathlib import Path

import numpy as np
import pytest

from acoustic_waves import export
from acoustic_waves.config import load_config
from acoustic_waves.model import build_model
from acoustic_waves.raster import LIMIT_PA, PRESSURE_RGB, SOLID_RGB, pressure_raster
from acoustic_waves.results import load_result
from acoustic_waves.solver import iter_frames
from scripts.simulate import main

SCENARIO = Path(__file__).resolve().parents[1] / "configs/04_layered_circle.toml"


@pytest.fixture
def small_config(tmp_path):
    config = tmp_path / "scenario.toml"
    config.write_text(SCENARIO.read_text().replace("h_m = 2.0", "h_m = 10.0"))
    return config


def test_export_from_cli(small_config, tmp_path):
    path = tmp_path / "run"
    args = [
        "--config",
        str(small_config),
        "--output",
        str(path),
        "--backend",
        "serial",
        "--dtype",
        "float64",
        "--steps",
        "12",
    ]
    main(args)
    data = load_result(path)
    meta = json.loads((path / "metadata.json").read_text())
    assert meta["compute_dtype"] == "float64" and meta["threads"] == 1
    model = build_model(load_config(small_config))
    traces = np.load(path / "receivers.npy")
    assert traces.shape == (14, 8) and traces.dtype == np.float64
    assert data.pressure.shape == (3, 150, 200) and data.pressure.dtype == np.float32
    assert isinstance(data.pressure, np.memmap)
    indices = [0, 10, 13]
    np.testing.assert_array_equal(np.load(path / "frame_steps.npy"), indices)
    np.testing.assert_array_equal(data.times, np.array(indices) * model.dt)
    np.testing.assert_array_equal(data.fluid, model.fluid_mask)
    np.testing.assert_array_equal(np.load(path / "velocity.npy"), model.c.astype(np.float32))
    for step, _, field in iter_frames(model, 12, backend="serial", snapshot_stride=1):
        if step in indices:
            np.testing.assert_array_equal(data.pressure[indices.index(step)], field.astype("f4"))
        # Each receiver in this 10 m grid lies at the corner of four cells.
        for i, r in enumerate(model.config.receivers):
            x, y = int(r.x / 10), int(r.y / 10)
            assert traces[step, i] == pytest.approx(
                field[y - 1 : y + 1, x - 1 : x + 1].mean(), abs=1e-16
            )
    with pytest.raises(SystemExit):
        main(args)
    assert (path / "metadata.json").read_text() == json.dumps(meta, indent=2)


def test_interrupted_export(small_config, tmp_path, monkeypatch):
    original = iter_frames

    def interrupted(*args, **kwargs):
        yield next(original(*args, **kwargs))
        raise RuntimeError("interrupted")

    monkeypatch.setattr(export, "iter_frames", interrupted)
    path = tmp_path / "interrupted"
    with pytest.raises(RuntimeError, match="interrupted"):
        export.export_result(small_config, path, backend="serial", steps=2)
    with pytest.raises(ValueError, match="incomplete"):
        load_result(path)


@pytest.mark.parametrize("file", ["times", "wavefield", "fluid_mask"])
def test_reject_inconsistent_result(small_config, tmp_path, file):
    path = tmp_path / "run"
    export.export_result(small_config, path, backend="serial", steps=0)
    if file == "times":
        np.save(path / "times.npy", [0.0, 1.0])
    else:
        np.save(path / f"{file}.npy", np.zeros(2))
    with pytest.raises(ValueError, match="inconsistent"):
        load_result(path)


def test_signed_raster_orientation_mask_and_fixed_scale():
    fluid = np.array([[True, False, True], [True, True, True]])
    field = LIMIT_PA * np.array([[0, 0, -2], [0.5, -0.5, 1]])
    rgb = pressure_raster(field, fluid)
    np.testing.assert_array_equal(rgb[0], PRESSURE_RGB[[192, 64, 256]])
    np.testing.assert_array_equal(rgb[1], [PRESSURE_RGB[128], SOLID_RGB, PRESSURE_RGB[0]])
    field[1, 2] *= 100
    np.testing.assert_array_equal(pressure_raster(field, fluid), rgb)
