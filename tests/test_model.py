import tomllib
from pathlib import Path

import numpy as np
import pytest

from acoustic_waves.config import ConfigError, load_config, parse_config
from acoustic_waves.model import build_model

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _modified(name: str, old: str, new: str):
    text = (CONFIG_DIR / name).read_text()
    assert old in text
    return tomllib.loads(text.replace(old, new))


@pytest.fixture(scope="module")
def m01():
    return build_model(load_config(CONFIG_DIR / "01_homogeneous.toml"))


@pytest.fixture(scope="module")
def m04():
    return build_model(load_config(CONFIG_DIR / "04_layered_circle.toml"))


def test_homogeneous_basics(m01):
    assert m01.grid.shape == (750, 1000)
    assert m01.fluid_mask.all()
    assert np.all(m01.c == 1500.0)
    assert m01.nu == pytest.approx(0.3)
    assert m01.n_steps == 3000
    assert m01.c.dtype == np.float64


def test_sponge_profile(m01):
    s = m01.sigma
    ny, nx = s.shape
    assert s[ny // 2, nx // 2] == 0.0
    # Corner cell center is 1 m from both edges, w = 410 m, smax = 180 1/s.
    assert s[0, 0] == pytest.approx(2 * 180.0 * (1 - 1 / 410) ** 2)
    assert s[ny // 2, 0] == pytest.approx(180.0 * (1 - 1 / 410) ** 2)
    # Sponge ends where the distance to the edge reaches w: x_204 = 409 m, x_205 = 411 m.
    assert s[ny // 2, 204] > 0.0
    assert s[ny // 2, 205] == 0.0
    # symmetric under left-right and up-down reflection
    assert np.allclose(s, s[:, ::-1])
    assert np.allclose(s, s[::-1, :])


def test_initial_pulse(m01):
    p0 = m01.p0
    assert 0.99 < p0.max() <= 1.0  # centers miss the pulse center slightly
    assert p0.min() >= 0.0
    j, i = np.nonzero(p0)
    h = m01.grid.h
    assert (i.min() + 0.5) * h >= 850 - 80 - h
    assert (i.max() + 0.5) * h <= 850 + 80 + h
    assert (j.min() + 0.5) * h >= 750 - 80 - h
    assert (j.max() + 0.5) * h <= 750 + 80 + h
    # sponge region is untouched by the pulse
    assert np.all(p0[m01.sigma > 0] == 0.0)


def test_layered_circle(m04):
    g = m04.grid
    assert m04.nu == pytest.approx(0.5)
    assert m04.c_max == 2500.0
    k = 300  # 600 m / 2 m
    fluid = m04.fluid_mask
    assert np.all(m04.c[:k, :] == 2500.0)  # no solids below the interface
    assert np.all(m04.c[k:, :][fluid[k:, :]] == 1500.0)
    # solid cells: count close to the disk area, and zero in c, sigma, p0
    n_solid = np.count_nonzero(~fluid)
    assert n_solid == pytest.approx(np.pi * 100.0**2 / g.h**2, rel=0.01)
    assert np.all(m04.c[~fluid] == 0.0)
    assert np.all(m04.sigma[~fluid] == 0.0)
    assert np.all(m04.p0[~fluid] == 0.0)
    # solid cells are all within R of the disk center
    X, Y = g.centers()
    r = np.hypot(X - 1350.0, Y - 750.0)
    assert np.all(r[~fluid] <= 100.0)
    assert np.all(r[fluid] > 100.0)


def test_schema_version_rejected():
    data = _modified("01_homogeneous.toml", "schema_version = 2", "schema_version = 3")
    with pytest.raises(ConfigError):
        parse_config(data)


def test_missing_key_rejected():
    data = _modified("01_homogeneous.toml", "c_m_s = 1500.0\n", "")
    with pytest.raises(ConfigError):
        parse_config(data)


def test_pulse_inside_sponge_rejected():
    data = _modified("01_homogeneous.toml", "x_m = 850.0", "x_m = 250.0")
    with pytest.raises(ConfigError):
        parse_config(data)


def test_interface_off_grid_rejected():
    data = _modified("04_layered_circle.toml", "interface_y_m = 600.0", "interface_y_m = 601.0")
    cfg = parse_config(data)
    with pytest.raises(ValueError):
        build_model(cfg)


def test_cfl_violation_rejected():
    data = _modified("01_homogeneous.toml", "dt_s = 0.0004", "dt_s = 0.001")
    cfg = parse_config(data)  # nu = 0.75 > 0.65
    with pytest.raises(ValueError):
        build_model(cfg)


@pytest.mark.parametrize(
    ("filename", "path"),
    [
        ("01_homogeneous.toml", ("unknown",)),
        ("01_homogeneous.toml", ("grid", "unknown")),
        ("01_homogeneous.toml", ("time", "unknown")),
        ("01_homogeneous.toml", ("medium", "unknown")),
        ("01_homogeneous.toml", ("initial_pulse", "unknown")),
        ("01_homogeneous.toml", ("boundary", "unknown")),
        ("01_homogeneous.toml", ("receivers", 0, "unknown")),
        ("01_homogeneous.toml", ("output", "unknown")),
        ("03_homogeneous_circle.toml", ("obstacles", 0, "unknown")),
    ],
)
def test_unknown_config_keys_rejected(filename, path):
    data = tomllib.loads((CONFIG_DIR / filename).read_text())
    table = data
    for key in path[:-1]:
        table = table[key]
    table[path[-1]] = True

    with pytest.raises(ConfigError, match="unknown key"):
        parse_config(data)


def test_receiver_outside_cell_center_interpolation_region_rejected():
    data = _modified(
        "01_homogeneous.toml",
        "position_m = [650.0, 750.0]",
        "position_m = [0.5, 750.0]",
    )
    with pytest.raises(ConfigError, match="interpolation region"):
        parse_config(data)


def test_receiver_with_solid_contributing_cell_rejected():
    data = _modified(
        "03_homogeneous_circle.toml",
        "position_m = [650.0, 750.0]",
        "position_m = [1250.0, 750.0]",
    )
    with pytest.raises(ConfigError, match="solid cell"):
        parse_config(data)


def test_zero_weight_solid_corners_do_not_reject_receiver():
    data = _modified(
        "03_homogeneous_circle.toml",
        "position_m = [650.0, 750.0]",
        "position_m = [1249.0, 751.0]",
    )
    cfg = parse_config(data)
    assert cfg.receivers[0].x == 1249.0
    assert cfg.receivers[0].y == 751.0