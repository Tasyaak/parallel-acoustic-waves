import pytest

from acoustic_waves.grid import (
    CFL_LIMIT,
    Grid,
    check_cfl,
    max_stable_dt,
    n_steps,
)


def test_shape_and_centers():
    g = Grid.from_size(lx=100.0, ly=60.0, h=2.0)
    assert (g.nx, g.ny) == (50, 30)
    assert g.shape == (30, 50)
    assert g.x[0] == pytest.approx(1.0)
    assert g.x[-1] == pytest.approx(99.0)
    assert g.y[0] == pytest.approx(1.0)
    X, Y = g.centers()
    assert X.shape == Y.shape == g.shape
    # [j, i] <-> (x_i, y_j)
    assert X[3, 7] == pytest.approx(g.x[7])
    assert Y[3, 7] == pytest.approx(g.y[3])


def test_non_integer_counts_rejected():
    with pytest.raises(ValueError):
        Grid.from_size(lx=101.0, ly=60.0, h=2.0)
    with pytest.raises(ValueError):
        Grid.from_size(lx=100.0, ly=60.0, h=0.0)


def test_interface_must_align_with_face():
    g = Grid.from_size(lx=100.0, ly=60.0, h=2.0)
    assert g.face_index(20.0) == 10
    with pytest.raises(ValueError):
        g.face_index(21.0)
    with pytest.raises(ValueError):
        g.face_index(60.0)


def test_cfl_check():
    h, c = 2.0, 2500.0
    dt = max_stable_dt(c, h)
    assert check_cfl(c, dt, h) == pytest.approx(CFL_LIMIT)
    with pytest.raises(ValueError):
        check_cfl(c, 1.01 * dt, h)


def test_n_steps():
    assert n_steps(1.0, 0.25) == 4
    with pytest.raises(ValueError):
        n_steps(1.0, 0.3)