"""Shared input, axes and raster playback for the presentation movies."""

import argparse
import json
import tomllib
from pathlib import Path

import numpy as np
from manim import (
    DOWN,
    LEFT,
    PI,
    RESAMPLING_ALGORITHMS,
    Group,
    ImageMobject,
    Line,
    Scene,
    Text,
    UpdateFromAlphaFunc,
    config,
    linear,
    tempconfig,
)
from pressure import INK, MUTED

from acoustic_waves.config import parse_config
from acoustic_waves.export import export_result
from acoustic_waves.grid import n_steps
from acoustic_waves.raster import pressure_raster
from acoustic_waves.results import Result, load_result


def scenario_result(source: Path) -> Result:
    if source.is_dir():
        return load_result(source)
    with source.open("rb") as stream:
        raw = tomllib.load(stream)
    cfg = parse_config(raw)
    final_step = n_steps(cfg.duration, cfg.dt)
    root = Path("results") / source.stem
    for metadata in sorted(root.glob("*/metadata.json")):
        try:
            meta = json.loads(metadata.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue  # An interrupted export can leave unfinished metadata.
        if (
            meta.get("status") == "complete"
            and meta.get("nt") == final_step
            and meta.get("config") == raw
        ):
            print(f"Using {metadata.parent}", flush=True)
            return load_result(metadata.parent)

    run = root / "presentation"
    suffix = 2
    while run.exists():
        run = root / f"presentation_{suffix}"
        suffix += 1
    print(f"Simulating {source} into {run}", flush=True)
    export_result(source, run, backend="serial")
    return load_result(run)


def render_cli(scene_type, count):
    parser = argparse.ArgumentParser(description=scene_type.__doc__)
    parser.add_argument(
        "scenario",
        type=Path,
        nargs=count,
        help="scenario TOML or completed simulation directory, in display order",
    )
    parser.add_argument("-o", "--output", type=Path, help="output MP4 path")
    args = parser.parse_args()
    stems = [p.stem if p.is_file() else f"{p.parent.name}_{p.name}" for p in args.scenario]
    filename = "_vs_".join(stems) if count == 2 else f"{stems[0]}_clean"
    output = args.output or Path("media/videos") / f"{filename}.mp4"
    if output.suffix != ".mp4":
        parser.error("the output filename must end in .mp4")
    try:
        results = [scenario_result(source) for source in args.scenario]
        with tempconfig(
            {
                "renderer": "cairo",
                "format": "mp4",
                "pixel_width": 1920,
                "pixel_height": 1080,
                "frame_rate": 30,
                "background_color": "#19232B",
                "output_file": output.name,
                "video_dir": str(output.parent.resolve()),
                "partial_movie_dir": str(
                    output.parent.resolve() / "partial_movie_files" / output.stem
                ),
                "disable_caching": True,
            }
        ):
            scene_type(*results).render()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


def add_field(scene: Scene, result: Result, center, scale):
    """Draw axes in metres and return one mutable, nearest-neighbour pressure image."""
    grid = result.config.grid
    width, height = grid.lx * scale, grid.ly * scale
    cx, cy = center
    x0, y0 = cx - width / 2, cy - height / 2
    field = ImageMobject(pressure_raster(result.pressure[0], result.fluid))
    field.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
    field.height = height
    field.move_to((cx, cy, 0))

    def line(x1, y1, x2, y2):
        return Line((x1, y1, 0), (x2, y2, 0), color=MUTED, stroke_width=1.5)

    scene.add(line(x0, y0, x0 + width, y0), line(x0, y0, x0, y0 + height))
    for fraction in np.linspace(0, 1, 5):
        x = x0 + fraction * width
        tick = line(x, y0, x, y0 - 0.08)
        number = Text(f"{fraction * grid.lx:g}", font_size=17, color=MUTED)
        scene.add(tick, number.next_to(tick, DOWN, buff=0.06))
    y_numbers = Group()
    for fraction in np.linspace(0, 1, 7):
        y = y0 + fraction * height
        tick = line(x0 - 0.08, y, x0, y)
        number = Text(f"{fraction * grid.ly:g}", font_size=17, color=MUTED)
        scene.add(tick)
        y_numbers.add(number.next_to(tick, LEFT, buff=0.07))
    scene.add(y_numbers)
    scene.add(Text("x (m)", font_size=21, color=INK).move_to((cx, y0 - 0.55, 0)))
    y_label = Text("y (m)", font_size=21, color=INK).rotate(PI / 2)
    scene.add(y_label.next_to(y_numbers, LEFT, buff=0.13))
    return field


def play_fields(scene, results, fields, indices, clock=None):
    """Display each column of snapshot indices for exactly one video frame."""
    count = len(indices[0])
    changing = Group(*fields)
    if clock is not None:
        changing.add(clock)
    scene.add(changing)

    def display(_, alpha):
        frame = min(round(alpha * count), count - 1)
        for result, field, sequence in zip(results, fields, indices, strict=True):
            field.pixel_array[:, :, :3] = pressure_raster(
                result.pressure[sequence[frame]], result.fluid
            )
        if clock is not None:
            clock.set_value(float(results[0].times[indices[0][frame]]))

    duration = np.nextafter(count * (1 / config.frame_rate), 0.0)
    scene.play(UpdateFromAlphaFunc(changing, display, rate_func=linear), run_time=duration)
