"""Read the NPY/JSON result contract without materializing a pressure history."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from acoustic_waves.config import Config, parse_config
from acoustic_waves.model import build_fluid_mask, build_sound_speed


def frame_steps(nt: int, stride: int) -> np.ndarray:
    """Include the final time level even when it falls between stride multiples."""
    return np.append(np.arange(0, nt, stride, dtype=np.int64), np.int64(nt))


@dataclass(frozen=True)
class Result:
    config: Config
    pressure: np.ndarray
    times: np.ndarray
    fluid: np.ndarray


def load_result(path: Path) -> Result:
    with (path / "metadata.json").open(encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("status") != "complete":
        raise ValueError("incomplete simulation result")
    cfg = parse_config(meta["config"])
    nt = meta["nt"]
    if type(nt) is not int or nt < 1:
        raise ValueError("invalid final step")
    steps = frame_steps(nt, cfg.snapshot_stride)
    ids = [r.id for r in cfg.receivers]
    expected = dict(
        schema_version=2,
        scenario_id=cfg.scenario_id,
        output_dtype=cfg.dtype,
        nx=cfg.grid.nx,
        ny=cfg.grid.ny,
        nf=len(steps),
        nr=len(ids),
        receiver_ids=ids,
        axis_order="time,y,x",
        y_direction="up",
        grid_location="cell_centered",
        pressure_unit="Pa",
        snapshot_stride=cfg.snapshot_stride,
    )
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"inconsistent result metadata: {key}")

    def array(name, shape, dtype):
        data = np.load(path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        if data.shape != shape or data.dtype != dtype or not data.flags.c_contiguous:
            raise ValueError(f"inconsistent shape, dtype or layout in {name}.npy")
        return data

    times = array("times", steps.shape, "float64")
    if not np.array_equal(array("frame_steps", steps.shape, "int64"), steps):
        raise ValueError("inconsistent frame steps")
    if not np.array_equal(times, steps * cfg.dt):
        raise ValueError("inconsistent frame times")
    shape = cfg.grid.shape
    fluid = array("fluid_mask", shape, "bool")
    c = array("velocity", shape, "float32")
    if not np.array_equal(fluid, build_fluid_mask(cfg.grid, cfg.obstacles)):
        raise ValueError("inconsistent fluid mask and configured geometry")
    expected_c = build_sound_speed(cfg.grid, cfg.medium, fluid).astype(np.float32)
    if not np.array_equal(c, expected_c):
        raise ValueError("inconsistent sound speed and configured medium")
    array("receivers", (nt + 1, len(ids)), "float64")
    pressure = array("wavefield", (len(steps), *shape), cfg.dtype)
    return Result(cfg, pressure, times, fluid)
