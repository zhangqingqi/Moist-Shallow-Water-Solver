"""Tests for grid construction and finite-difference operators."""

from __future__ import annotations

import numpy as np
import pytest

from betaplane_swe.grid import (
    ddx_periodic,
    ddy_dirichlet_v,
    ddy_neumann,
    divergence,
    laplacian,
    make_grid,
    make_sponge,
)


def test_make_grid_basic_shapes():
    grid = make_grid(Lx=40.0, Ly=10.0, Nx=500, Ny=125, beta=0.5)
    assert grid.x.shape == (500,)
    assert grid.y.shape == (125,)
    assert grid.X.shape == (125, 500)
    assert grid.Y.shape == (125, 500)
    assert grid.f.shape == (125, 500)
    assert pytest.approx(grid.dx) == 40.0 / 500.0
    assert pytest.approx(grid.dy) == 10.0 / 124.0
    # f = beta * y; on the equator (mid row) it should be zero
    j_eq = int(np.argmin(np.abs(grid.y)))
    assert abs(grid.f[j_eq, 0]) < 1.0e-12


def test_ddx_periodic_against_sin():
    Nx = 256
    Lx = 2.0 * np.pi
    grid = make_grid(Lx=Lx, Ly=2.0, Nx=Nx, Ny=8, beta=0.0)
    # field f(x) = sin(k x) -> df/dx = k cos(k x)
    k = 4.0
    field = np.sin(k * grid.X)
    deriv = ddx_periodic(field, grid.dx)
    expected = k * np.cos(k * grid.X)
    err = np.max(np.abs(deriv - expected))
    # 2nd-order centered scheme: leading error is k^3 dx^2 / 6, which for
    # k=4 and dx = 2*pi/256 is ~ 6.4e-3.  We allow 1e-2 absolute.
    assert err < 1.0e-2, f"max abs error = {err}"


def test_ddy_neumann_zero_at_walls():
    """ddy_neumann enforces zero derivative at the meridional walls."""
    grid = make_grid(Lx=4.0, Ly=4.0, Nx=8, Ny=21, beta=0.0)
    # field = cos(pi y / Ly) -> dfield/dy = -pi/Ly * sin(...)
    field = np.cos(np.pi * grid.Y / 4.0)
    deriv = ddy_neumann(field, grid.dy)
    # Wall rows should be exactly zero (boundary condition)
    assert np.all(deriv[0, :] == 0.0)
    assert np.all(deriv[-1, :] == 0.0)


def test_divergence_of_solid_rotation_is_zero():
    grid = make_grid(Lx=4.0, Ly=4.0, Nx=64, Ny=33, beta=0.0)
    # u = -y, v = x (gradient of -1 streamfunction; rotation): div should be 0
    u = -grid.Y
    v = grid.X.copy()
    # v at walls is non-zero so divergence_of_solid_rotation only meaningful interior
    # but since v wall is not zero we'll just check interior cells
    div = divergence(u, v, grid.dx, grid.dy)
    interior = div[2:-2, 2:-2]
    assert np.max(np.abs(interior)) < 1.0e-12


def test_laplacian_of_constant_is_zero():
    grid = make_grid(Lx=4.0, Ly=4.0, Nx=32, Ny=17, beta=0.0)
    field = np.full_like(grid.X, 3.14)
    lap = laplacian(field, grid.dx, grid.dy)
    assert np.max(np.abs(lap)) < 1.0e-14


def test_sponge_mask_zero_in_interior_max_at_walls():
    y = np.linspace(-5.0, 5.0, 51)
    mask = make_sponge(y, frac=0.2, strength=2.0)
    j_mid = len(y) // 2
    assert mask[j_mid] == 0.0
    assert pytest.approx(mask[0]) == 2.0
    assert pytest.approx(mask[-1]) == 2.0
    # smooth and monotone increase from interior edge to wall
    inner_edge = int(0.8 * (len(y) // 2)) + len(y) // 2
    assert mask[inner_edge - 1] < 1.0e-3
    diffs = np.diff(mask[len(y) // 2 :])
    assert np.all(diffs >= -1.0e-12)
