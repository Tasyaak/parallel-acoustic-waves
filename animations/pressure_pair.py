"""Render two pressure fields side by side at common physical times."""

import numpy as np
from _pressure_panels import add_field, play_fields, render_cli
from manim import LEFT, DecimalNumber, ImageMobject, Line, Scene, Text
from pressure import INK, INTERFACE, MUTED

from acoustic_waves.raster import LIMIT_PA, PRESSURE_RGB


def common_snapshots(left, right):
    """Match saved times, allowing for roundoff in step * dt."""
    upper = np.searchsorted(right, left).clip(0, len(right) - 1)
    lower = (upper - 1).clip(0)
    nearest = np.where(abs(right[lower] - left) < abs(right[upper] - left), lower, upper)
    match = np.isclose(left, right[nearest], rtol=1e-12, atol=0)
    if match.sum() < 2:
        raise ValueError("The runs need at least two common snapshot times for a comparison.")
    return np.flatnonzero(match), nearest[match]


class PressurePair(Scene):
    """Compare two scenarios from left to right at matching physical times."""

    def __init__(self, left, right):
        super().__init__()
        self.results = (left, right)

    def construct(self):
        indices = common_snapshots(*(r.times for r in self.results))
        grids = [r.config.grid for r in self.results]
        scale = min(5.54 / max(g.lx for g in grids), 5.20 / max(g.ly for g in grids))
        fields = []
        cy = 0.34
        title_y = cy + max(g.ly for g in grids) * scale / 2 + 0.43
        for result, cx in zip(self.results, (-2.95, 3.90), strict=True):
            field = add_field(self, result, (cx, cy), scale)
            fields.append(field)
            cfg = result.config
            medium = (
                "Two-layer medium" if cfg.medium.interface_y is not None else "Homogeneous medium"
            )
            if cfg.obstacles:
                medium += " + rigid circle" if len(cfg.obstacles) == 1 else " + rigid obstacles"
            scenario = cfg.scenario_id.split("_", 1)[0]
            title = Text(f"{scenario} · {medium}", font_size=28, color=INK)
            if title.width > 5.8:
                title.scale_to_fit_width(5.8)
            self.add(title.move_to((cx, title_y, 0)))
            interface = result.config.medium.interface_y
            if interface is not None:
                y = field.get_bottom()[1] + interface * scale
                self.add_foreground_mobject(
                    Line(
                        (field.get_left()[0], y, 0),
                        (field.get_right()[0], y, 0),
                        color=INTERFACE,
                        stroke_width=1.5,
                    )
                )

        y = -3.22
        self.add(Text("Time (s)", font_size=21, color=INK).move_to((-4.25, y, 0)))
        clock = DecimalNumber(
            0, mob_class=Text, num_decimal_places=3, font_size=24, color=INK, edge_to_fix=LEFT
        ).move_to((-3.10, y, 0))
        self.add(Text("Pressure (Pa)", font_size=21, color=INK).move_to((0.0, y, 0)))
        bar = ImageMobject(PRESSURE_RGB[np.newaxis, :, :])
        bar.stretch_to_fit_width(2.8).stretch_to_fit_height(0.14).move_to((2.65, y, 0))
        self.add(bar)
        for x, value in ((1.25, f"≤ −{LIMIT_PA:.2f}"), (2.65, "0"), (4.05, f"≥ +{LIMIT_PA:.2f}")):
            self.add(Text(value, font_size=16, color=MUTED).move_to((x, y - 0.24, 0)))
        play_fields(self, self.results, fields, indices, clock)


if __name__ == "__main__":
    render_cli(PressurePair, 2)
