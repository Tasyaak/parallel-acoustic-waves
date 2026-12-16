"""Render one pressure field with coordinate axes."""

from _pressure_panels import add_field, play_fields, render_cli
from manim import Scene


class CleanPressure(Scene):
    """Render one pressure field with only its axes, ticks and units."""

    def __init__(self, result):
        super().__init__()
        self.result = result

    def construct(self):
        grid = self.result.config.grid
        scale = min(12.4 / grid.lx, 6.85 / grid.ly)
        field = add_field(self, self.result, (0.35, 0.25), scale)
        play_fields(self, [self.result], [field], [range(len(self.result.times))])


if __name__ == "__main__":
    render_cli(CleanPressure, 1)
