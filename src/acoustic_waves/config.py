"""Scenario configuration: TOML loading and validation (schema_version 2)."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from acoustic_waves.grid import Grid

SCHEMA_VERSION = 2
DTYPES = ("float32", "float64")


class ConfigError(ValueError):
    """Invalid or incomplete scenario configuration."""


@dataclass(frozen=True)
class MediumConfig:
    kind: str  # "homogeneous" or "layered"
    density: float
    c_lower: float  # equals c_upper for a homogeneous medium
    c_upper: float
    interface_y: float | None  # None for a homogeneous medium

    @property
    def c_max(self) -> float:
        return max(self.c_lower, self.c_upper)


@dataclass(frozen=True)
class PulseConfig:
    x: float
    y: float
    radius: float
    amplitude: float


@dataclass(frozen=True)
class SpongeConfig:
    width: float
    sigma_max: float


@dataclass(frozen=True)
class ObstacleConfig:
    id: str
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class ReceiverConfig:
    id: str
    x: float
    y: float


@dataclass(frozen=True)
class Config:
    scenario_id: str
    grid: Grid
    dt: float
    duration: float
    medium: MediumConfig
    pulse: PulseConfig
    sponge: SpongeConfig
    obstacles: tuple[ObstacleConfig, ...]
    receivers: tuple[ReceiverConfig, ...]
    snapshot_stride: int
    dtype: str


# ----------------------------------------------------------------------------
# low-level parsing helpers
# ----------------------------------------------------------------------------
def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ConfigError(f"missing section [{key}]")
    return value


def _check_keys(table: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(table) - allowed
    if unknown:
        names = ", ".join(sorted(unknown))
        raise ConfigError(f"unknown key(s) in {where}: {names}")


def _is_real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _number(
    table: dict[str, Any],
    key: str,
    where: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    if key not in table:
        raise ConfigError(f"missing key '{key}' in {where}")
    value = table[key]
    if not _is_real(value):
        raise ConfigError(f"'{key}' in {where} must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise ConfigError(f"'{key}' in {where} must be finite")
    if positive and value <= 0.0:
        raise ConfigError(f"'{key}' in {where} must be positive, got {value}")
    if nonnegative and value < 0.0:
        raise ConfigError(f"'{key}' in {where} must be nonnegative, got {value}")
    return value


def _string(table: dict[str, Any], key: str, where: str) -> str:
    if key not in table:
        raise ConfigError(f"missing key '{key}' in {where}")
    value = table[key]
    if not isinstance(value, str) or not value:
        raise ConfigError(f"'{key}' in {where} must be a non-empty string")
    return value


def _point(table: dict[str, Any], key: str, where: str) -> tuple[float, float]:
    if key not in table:
        raise ConfigError(f"missing key '{key}' in {where}")
    value = table[key]
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(_is_real(v) and math.isfinite(v) for v in value)
    ):
        raise ConfigError(f"'{key}' in {where} must be [x, y] with finite numbers")
    return float(value[0]), float(value[1])


# ----------------------------------------------------------------------------
# section parsers
# ----------------------------------------------------------------------------
def _parse_medium(data: dict[str, Any]) -> MediumConfig:
    t = _section(data, "medium")
    where = "[medium]"
    density = _number(t, "density_kg_m3", where, positive=True)
    kind = _string(t, "kind", where)
    if kind == "homogeneous":
        _check_keys(t, {"density_kg_m3", "kind", "c_m_s"}, where)
        c = _number(t, "c_m_s", where, positive=True)
        return MediumConfig(kind, density, c, c, None)
    if kind == "layered":
        _check_keys(
            t,
            {"density_kg_m3", "kind", "c_lower_m_s", "c_upper_m_s", "interface_y_m"},
            where,
        )
        return MediumConfig(
            kind=kind,
            density=density,
            c_lower=_number(t, "c_lower_m_s", where, positive=True),
            c_upper=_number(t, "c_upper_m_s", where, positive=True),
            interface_y=_number(t, "interface_y_m", where, positive=True),
        )
    raise ConfigError(f"unknown medium kind {kind!r} (use 'homogeneous' or 'layered')")


def _parse_obstacles(data: dict[str, Any]) -> tuple[ObstacleConfig, ...]:
    raw = data.get("obstacles", [])
    if not isinstance(raw, list):
        raise ConfigError("'obstacles' must be a list")
    out = []
    for k, t in enumerate(raw):
        if not isinstance(t, dict):
            raise ConfigError(f"obstacles[{k}] must be a table")
        where = f"obstacles[{k}]"
        _check_keys(t, {"id", "center_m", "radius_m"}, where)
        x, y = _point(t, "center_m", where)
        out.append(
            ObstacleConfig(
                id=_string(t, "id", where),
                x=x,
                y=y,
                radius=_number(t, "radius_m", where, positive=True),
            )
        )
    return tuple(out)


def _parse_receivers(data: dict[str, Any]) -> tuple[ReceiverConfig, ...]:
    raw = data.get("receivers", [])
    if not isinstance(raw, list):
        raise ConfigError("'receivers' must be a list")
    out = []
    for k, t in enumerate(raw):
        if not isinstance(t, dict):
            raise ConfigError(f"receivers[{k}] must be a table")
        where = f"receivers[{k}]"
        _check_keys(t, {"id", "position_m"}, where)
        x, y = _point(t, "position_m", where)
        out.append(ReceiverConfig(id=_string(t, "id", where), x=x, y=y))
    return tuple(out)


# ----------------------------------------------------------------------------
# geometric consistency
# ----------------------------------------------------------------------------
def _validate_geometry(
    grid: Grid,
    medium: MediumConfig,
    pulse: PulseConfig,
    sponge: SpongeConfig,
    obstacles: tuple[ObstacleConfig, ...],
    receivers: tuple[ReceiverConfig, ...],
) -> None:
    w = sponge.width
    if 2.0 * w >= min(grid.lx, grid.ly):
        raise ConfigError("sponge width must be less than half of the smaller box side")

    def inside_physical_region(x: float, y: float, r: float) -> bool:
        return (
            x - r >= w and x + r <= grid.lx - w and y - r >= w and y + r <= grid.ly - w
        )

    if not inside_physical_region(pulse.x, pulse.y, pulse.radius):
        raise ConfigError("initial pulse support must lie outside the sponge")

    if medium.kind == "layered":
        yi = medium.interface_y
        assert yi is not None
        if not 0.0 < yi < grid.ly:
            raise ConfigError("interface_y_m must lie inside the box")
        if not pulse.y - pulse.radius > yi:
            raise ConfigError("pulse support must lie strictly above the interface")

    seen: set[str] = set()
    for ob in obstacles:
        if ob.id in seen:
            raise ConfigError(f"duplicate obstacle id {ob.id!r}")
        seen.add(ob.id)
        if not inside_physical_region(ob.x, ob.y, ob.radius):
            raise ConfigError(f"obstacle {ob.id!r} must lie outside the sponge")
        if medium.kind == "layered":
            assert medium.interface_y is not None
            if not ob.y - ob.radius > medium.interface_y:
                raise ConfigError(
                    f"obstacle {ob.id!r} must lie entirely in the upper layer"
                )
        if math.hypot(ob.x - pulse.x, ob.y - pulse.y) <= ob.radius + pulse.radius:
            raise ConfigError(f"obstacle {ob.id!r} overlaps the initial pulse")

    seen = set()
    for rc in receivers:
        if rc.id in seen:
            raise ConfigError(f"duplicate receiver id {rc.id!r}")
        seen.add(rc.id)
        if not (0.0 < rc.x < grid.lx and 0.0 < rc.y < grid.ly):
            raise ConfigError(f"receiver {rc.id!r} lies outside the box")

        xi = rc.x / grid.h - 0.5
        yi = rc.y / grid.h - 0.5
        tol = 1e-12 * max(grid.nx, grid.ny)
        if not (-tol <= xi <= grid.nx - 1 + tol and -tol <= yi <= grid.ny - 1 + tol):
            raise ConfigError(
                f"receiver {rc.id!r} lies outside the cell-center interpolation region"
            )

        xi = min(max(xi, 0.0), grid.nx - 1.0)
        yi = min(max(yi, 0.0), grid.ny - 1.0)
        i_nearest, j_nearest = round(xi), round(yi)
        if abs(xi - i_nearest) <= tol:
            xi = float(i_nearest)
        if abs(yi - j_nearest) <= tol:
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
        for j, i, weight in corners:
            if weight == 0.0:
                continue
            x_cell = (i + 0.5) * grid.h
            y_cell = (j + 0.5) * grid.h
            if any(
                (x_cell - ob.x) ** 2 + (y_cell - ob.y) ** 2 <= ob.radius**2
                for ob in obstacles
            ):
                raise ConfigError(
                    f"receiver {rc.id!r} interpolation stencil includes a solid cell"
                )


# ----------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------
def parse_config(data: dict[str, Any]) -> Config:
    """Validate a parsed TOML dictionary and return a Config."""
    _check_keys(
        data,
        {
            "schema_version",
            "scenario_id",
            "grid",
            "time",
            "medium",
            "initial_pulse",
            "boundary",
            "obstacles",
            "receivers",
            "output",
        },
        "top level",
    )
    version = data.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ConfigError(f"schema_version must be {SCHEMA_VERSION}, got {version!r}")
    scenario_id = _string(data, "scenario_id", "top level")

    g = _section(data, "grid")
    _check_keys(g, {"lx_m", "ly_m", "h_m"}, "[grid]")
    grid = Grid.from_size(
        _number(g, "lx_m", "[grid]", positive=True),
        _number(g, "ly_m", "[grid]", positive=True),
        _number(g, "h_m", "[grid]", positive=True),
    )

    t = _section(data, "time")
    _check_keys(t, {"dt_s", "duration_s"}, "[time]")
    dt = _number(t, "dt_s", "[time]", positive=True)
    duration = _number(t, "duration_s", "[time]", positive=True)

    medium = _parse_medium(data)

    p = _section(data, "initial_pulse")
    _check_keys(p, {"x_m", "y_m", "radius_m", "amplitude_pa"}, "[initial_pulse]")
    pulse = PulseConfig(
        x=_number(p, "x_m", "[initial_pulse]"),
        y=_number(p, "y_m", "[initial_pulse]"),
        radius=_number(p, "radius_m", "[initial_pulse]", positive=True),
        amplitude=_number(p, "amplitude_pa", "[initial_pulse]", positive=True),
    )

    b = _section(data, "boundary")
    _check_keys(b, {"sponge_width_m", "sigma_max_s_inv"}, "[boundary]")
    sponge = SpongeConfig(
        width=_number(b, "sponge_width_m", "[boundary]", nonnegative=True),
        sigma_max=_number(b, "sigma_max_s_inv", "[boundary]", nonnegative=True),
    )

    obstacles = _parse_obstacles(data)
    receivers = _parse_receivers(data)

    o = _section(data, "output")
    _check_keys(o, {"snapshot_stride", "dtype"}, "[output]")
    stride_f = _number(o, "snapshot_stride", "[output]", positive=True)
    if stride_f != int(stride_f):
        raise ConfigError("snapshot_stride must be an integer")
    dtype = _string(o, "dtype", "[output]")
    if dtype not in DTYPES:
        raise ConfigError(f"output dtype must be one of {DTYPES}, got {dtype!r}")

    _validate_geometry(grid, medium, pulse, sponge, obstacles, receivers)

    return Config(
        scenario_id=scenario_id,
        grid=grid,
        dt=dt,
        duration=duration,
        medium=medium,
        pulse=pulse,
        sponge=sponge,
        obstacles=obstacles,
        receivers=receivers,
        snapshot_stride=int(stride_f),
        dtype=dtype,
    )


def load_config(path: str | Path) -> Config:
    """Read a TOML scenario file and return a validated Config."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    return parse_config(data)