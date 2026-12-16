"""Render one completed ACOUSTIC_RESULT using Manim's Cairo renderer."""

import os
from pathlib import Path

import numpy as np
from manim import (
    LEFT,
    ORIGIN,
    RESAMPLING_ALGORITHMS,
    Circle,
    DashedVMobject,
    DecimalNumber,
    Group,
    ImageMobject,
    Line,
    Rectangle,
    Scene,
    Text,
    UpdateFromAlphaFunc,
    config,
    linear,
)

from acoustic_waves.raster import LIMIT_PA, PRESSURE_RGB, SOLID_RGB, pressure_raster
from acoustic_waves.results import load_result

INK = "#F0F2F4"
MUTED = "#BDC8CF"
LINE = "#576973"
INTERFACE = "#348276"
PULSE = "#675439"


class PressureField(Scene):
    def construct(self):
        if "ACOUSTIC_RESULT" not in os.environ:
            raise ValueError("Set ACOUSTIC_RESULT to a completed simulation directory")
        result = load_result(Path(os.environ["ACOUSTIC_RESULT"]))
        cfg = result.config
        # External NPY contents are not part of Manim's animation cache key.
        config.disable_caching = True
        self.camera.background_color = "#19232B"

        def point(x, y):
            return np.array([x, y, 0.0])

        def label(value, x, y, size=21, color=INK, left=False):
            mob = Text(value, font_size=size, color=color)
            mob.move_to(point(x, y), aligned_edge=LEFT if left else ORIGIN)
            self.add(mob)
            return mob

        grid = cfg.grid
        scale = min(8.0 / grid.lx, 5.95 / grid.ly)
        width, height = grid.lx * scale, grid.ly * scale
        cx, cy = -2.25, -0.06
        x0, y0 = cx - width / 2, cy - height / 2

        def xy(x_m, y_m):
            return point(x0 + scale * x_m, y0 + scale * y_m)

        medium = cfg.medium
        title = "Two-layer medium" if medium.interface_y is not None else "Homogeneous medium"
        if cfg.obstacles:
            title += " with rigid obstacles"
        label(title, -6.65, 3.55, 34, left=True)
        self.add(Line(point(-6.65, 3.18), point(6.65, 3.18), color=LINE, stroke_width=1))
        for fraction in (0, 0.25, 0.5, 0.75, 1):
            x = x0 + width * fraction
            self.add(Line(point(x, y0), point(x, y0 - 0.07), color=MUTED))
            label(f"{grid.lx * fraction:g}", x, y0 - 0.24, 16, MUTED)
        for fraction in (0, 0.5, 1):
            y = y0 + height * fraction
            self.add(Line(point(x0 - 0.07, y), point(x0, y), color=MUTED))
            label(f"{grid.ly * fraction:g}", x0 - 0.40, y, 16, MUTED)
        label("x (m)", cx, y0 - 0.65, 20)
        label("y (m)", x0 - 0.49, cy + 0.64, 18)

        side = 2.38
        label("Physical time (s)", side, 2.68, 22, MUTED, True)
        clock = DecimalNumber(
            0,
            mob_class=Text,
            font_size=40,
            color=INK,
            num_decimal_places=3,
            group_with_commas=False,
        )
        clock.move_to(point(side, 2.10), aligned_edge=LEFT)

        label("Pressure (Pa)", side, 1.30, 23, INK, True)
        bar = ImageMobject(PRESSURE_RGB[np.newaxis, :, :])
        bar.stretch_to_fit_width(3.65).stretch_to_fit_height(0.20)
        bar.move_to(point(side + 1.825, 0.87))
        self.add(bar)
        for frac, value in ((0, f"≤ −{LIMIT_PA:.2f}"), (0.5, "0"), (1, f"≥ +{LIMIT_PA:.2f}")):
            label(value, side + 3.65 * frac, 0.55, 17, MUTED)

        label("Sound speed", side, -0.13, 23, INK, True)
        if medium.interface_y is None:
            label(f"{medium.c_upper:g} m/s", side, -0.59, 21, MUTED, True)
        else:
            for y, layer, speed in (
                (-0.59, "Upper", medium.c_upper),
                (-0.99, "Lower", medium.c_lower),
            ):
                label(f"{layer}    {speed:g} m/s", side, y, 21, MUTED, True)

        field = ImageMobject(pressure_raster(result.pressure[0], result.fluid))
        field.set_resampling_algorithm(RESAMPLING_ALGORITHMS["nearest"])
        field.height = height
        field.move_to(point(cx, cy))
        changing = Group(field, clock)
        self.add(changing)

        key_x, text_x = side + 0.17, side + 0.55
        marker = Circle(radius=0.052, color=PULSE, stroke_width=2.2)
        self.add(marker.move_to(xy(cfg.pulse.x, cfg.pulse.y)))
        self.add(Circle(radius=0.055, color=MUTED, stroke_width=2.2).move_to(point(key_x, -1.62)))
        label("Initial pulse center", text_x, -1.62, 18, MUTED, True)

        w = cfg.sponge.width
        if w > 0 and cfg.sponge.sigma_max > 0:
            inner = Rectangle(
                width=width - 2 * w * scale,
                height=height - 2 * w * scale,
                color=LINE,
                stroke_width=1.2,
                stroke_opacity=0.68,
            )
            self.add(DashedVMobject(inner.move_to(point(cx, cy)), num_dashes=90))
            dash = Line(point(side, -2.04), point(side + 0.34, -2.04), color=MUTED)
            self.add(DashedVMobject(dash, num_dashes=3))
            label("Sponge inner edge", text_x, -2.04, 18, MUTED, True)
        if medium.interface_y is not None:
            y = medium.interface_y
            self.add(Line(xy(0, y), xy(grid.lx, y), color=INTERFACE, stroke_width=1.6))
            self.add(Line(point(side, -2.46), point(side + 0.34, -2.46), color=INTERFACE))
            label(f"Interface at {y:g} m", text_x, -2.46, 18, MUTED, True)
        if cfg.obstacles:
            color = "#" + bytes(SOLID_RGB).hex()
            key = Rectangle(
                width=0.21,
                height=0.18,
                color=MUTED,
                stroke_width=1,
                fill_color=color,
                fill_opacity=1,
            )
            self.add(key.move_to(point(key_x, -2.88)))
            label("Rigid obstacle", text_x, -2.88, 18, MUTED, True)

        count = len(result.times)

        def display(_, alpha):
            index = min(round(alpha * count), count - 1)
            field.pixel_array[:, :, :3] = pressure_raster(result.pressure[index], result.fluid)
            clock.set_value(float(result.times[index]))

        # Keep Manim's half-open video-time range at exactly count samples, even
        # when floating-point division rounds the right endpoint slightly up.
        duration = np.nextafter(count * (1 / config.frame_rate), 0.0)
        self.play(UpdateFromAlphaFunc(changing, display, rate_func=linear), run_time=duration)
