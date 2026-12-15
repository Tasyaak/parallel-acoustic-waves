"""Stream solver results to a new directory following docs/data_format.md."""

import json
import platform
import tomllib
from pathlib import Path

import numba
import numpy as np
from numpy.lib.format import open_memmap

from acoustic_waves.config import parse_config
from acoustic_waves.model import build_model
from acoustic_waves.receivers import receiver_weights, sample_receiver
from acoustic_waves.results import frame_steps
from acoustic_waves.solver import iter_frames


def export_result(
    config_path: Path, path: Path, backend="parallel", dtype="float32", threads=None, steps=None
) -> None:
    with config_path.open("rb") as f:
        raw = tomllib.load(f)
    cfg = parse_config(raw)
    model = build_model(cfg)
    nt = model.n_steps if steps is None else steps + 1
    frames = iter_frames(model, nt - 1, dtype, backend, threads, snapshot_stride=1)
    # Validate the execution settings before reserving the output path.
    first = next(frames)
    indices = frame_steps(nt, cfg.snapshot_stride)
    weights = [receiver_weights(model, r) for r in cfg.receivers]
    path.mkdir(parents=True, exist_ok=False)
    meta_path = path / "metadata.json"
    metadata = dict(
        schema_version=2,
        scenario_id=cfg.scenario_id,
        run_id=path.name,
        config=raw,
        backend=backend,
        compute_dtype=np.dtype(dtype).name,
        output_dtype=cfg.dtype,
        threads=(threads or numba.get_num_threads()) if backend == "parallel" else 1,
        nx=model.grid.nx,
        ny=model.grid.ny,
        nt=nt,
        nf=len(indices),
        nr=len(weights),
        axis_order="time,y,x",
        grid_location="cell_centered",
        y_direction="up",
        pressure_unit="Pa",
        receiver_ids=[r.id for r in cfg.receivers],
        snapshot_stride=cfg.snapshot_stride,
        cfl=model.nu,
        software_versions=dict(
            python=platform.python_version(), numpy=np.__version__, numba=numba.__version__
        ),
        status="incomplete",
    )
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    np.save(path / "fluid_mask.npy", model.fluid_mask)
    np.save(path / "velocity.npy", model.c.astype(np.float32))
    np.save(path / "frame_steps.npy", indices)
    np.save(path / "times.npy", indices * model.dt)
    wave = open_memmap(
        path / "wavefield.npy", mode="w+", dtype=cfg.dtype, shape=(len(indices), *model.grid.shape)
    )
    traces = open_memmap(
        path / "receivers.npy", mode="w+", dtype="float64", shape=(nt + 1, len(weights))
    )
    solid = ~model.fluid_mask
    frame = 0
    for expected_step in range(nt + 1):
        step, time_s, pressure = first if expected_step == 0 else next(frames)
        if step != expected_step or time_s != step * model.dt:
            raise ValueError("unexpected solver time level")
        traces[step] = [sample_receiver(pressure, w) for w in weights]
        if step == indices[frame]:
            wave[frame] = pressure
            if not np.isfinite(wave[frame]).all() or np.any(wave[frame][solid] != 0):
                raise ValueError(f"invalid stored pressure at step {step}")
            frame += 1
    if not np.isfinite(traces).all():
        raise ValueError("nonfinite receiver history")
    frames.close()
    wave.flush()
    traces.flush()
    del wave, traces
    metadata["status"] = "complete"
    temp = meta_path.with_suffix(".tmp")
    temp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temp.replace(meta_path)
