"""Signed pressure colors shared by the field and its scale bar."""

import numpy as np

LIMIT_PA = 0.10
SOLID_RGB = (43, 53, 62)
# Piecewise linear blue / off-white / red, with an exact neutral center bin.
_PALETTE = np.array([(29, 74, 158), (247, 246, 242), (182, 40, 48)])
PRESSURE_RGB = (
    np.column_stack([np.interp(np.arange(257), [0, 128, 256], channel) for channel in _PALETTE.T])
    .round()
    .astype(np.uint8)
)


def pressure_raster(pressure: np.ndarray, fluid: np.ndarray) -> np.ndarray:
    """Convert a single bottom-origin pressure plane to a top-origin RGB image."""
    if not np.isfinite(pressure).all() or np.any(pressure[~fluid] != 0):
        raise ValueError("invalid pressure frame")
    fraction = np.clip(pressure, -LIMIT_PA, LIMIT_PA) / LIMIT_PA
    rgb = PRESSURE_RGB[np.rint(128 * (fraction + 1)).astype(np.intp)]
    rgb[~fluid] = SOLID_RGB
    return rgb[::-1]
