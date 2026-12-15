"""Cell-centered bilinear receiver sampling."""

import math

import numpy as np

from acoustic_waves.config import ReceiverConfig
from acoustic_waves.model import Model


def receiver_weights(model: Model, receiver: ReceiverConfig) -> tuple[tuple[int, int, float], ...]:
    grid = model.grid
    xi = receiver.x / grid.h - 0.5
    yi = receiver.y / grid.h - 0.5
    tolerance = 1e-12 * max(grid.nx, grid.ny)
    if not (
        -tolerance <= xi <= grid.nx - 1 + tolerance and -tolerance <= yi <= grid.ny - 1 + tolerance
    ):
        raise ValueError(f"receiver {receiver.id!r} is outside cell-center interpolation bounds")

    xi = min(max(xi, 0.0), grid.nx - 1.0)
    yi = min(max(yi, 0.0), grid.ny - 1.0)
    i_nearest, j_nearest = round(xi), round(yi)
    if abs(xi - i_nearest) <= tolerance:
        xi = float(i_nearest)
    if abs(yi - j_nearest) <= tolerance:
        yi = float(j_nearest)

    i0 = min(int(math.floor(xi)), grid.nx - 2)
    j0 = min(int(math.floor(yi)), grid.ny - 2)
    fx, fy = xi - i0, yi - j0
    corners = (
        (j0, i0, (1.0 - fx) * (1.0 - fy)),
        (j0, i0 + 1, fx * (1.0 - fy)),
        (j0 + 1, i0, (1.0 - fx) * fy),
        (j0 + 1, i0 + 1, fx * fy),
    )
    weights = tuple((j, i, weight) for j, i, weight in corners if weight > 0.0)
    if any(not model.fluid_mask[j, i] for j, i, _ in weights):
        raise ValueError(f"receiver {receiver.id!r} has a solid contributing cell")
    return weights


def sample_receiver(field: np.ndarray, weights: tuple[tuple[int, int, float], ...]) -> float:
    return float(sum(float(field[j, i]) * weight for j, i, weight in weights))
