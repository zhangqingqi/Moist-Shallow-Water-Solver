"""Donor-cell upwind advection of moisture: positivity and conservation."""

from __future__ import annotations

import numpy as np

from betaplane_swe.grid import make_grid
from betaplane_swe.moisture import advect_q_upwind


def test_advection_zero_velocity_no_change():
    grid = make_grid(Lx=4.0, Ly=4.0, Nx=64, Ny=33, beta=0.0)
    q = np.exp(-((grid.X - 2.0) ** 2 + grid.Y ** 2))
    u = np.zeros_like(q)
    v = np.zeros_like(q)
    dq = advect_q_upwind(q, u, v, grid.dx, grid.dy)
    assert np.max(np.abs(dq)) < 1.0e-14


def test_advection_uniform_x_translation_preserves_mass_and_positivity():
    grid = make_grid(Lx=8.0, Ly=4.0, Nx=128, Ny=33, beta=0.0)
    # Gaussian blob in the centre
    q = np.exp(-((grid.X - 4.0) ** 2 + grid.Y ** 2))
    u = np.full_like(q, 0.5)              # uniform eastward flow
    v = np.zeros_like(q)
    dt = 0.5 * grid.dx / 0.5              # CFL-safe
    initial_mass = q.sum() * grid.dx * grid.dy
    initial_min = q.min()

    # Forward Euler with the upwind tendency
    n_steps = 100
    for _ in range(n_steps):
        dq = advect_q_upwind(q, u, v, grid.dx, grid.dy)
        q = q + dt * dq
        # zero-flux walls: v = 0 enforced inside the scheme already

    final_mass = q.sum() * grid.dx * grid.dy
    # Mass should be conserved exactly (periodic x), to round-off
    assert abs(final_mass - initial_mass) / initial_mass < 1.0e-10
    # No negative values introduced
    assert q.min() >= initial_min - 1.0e-12


def test_advection_meridional_wall_no_outflow():
    grid = make_grid(Lx=4.0, Ly=4.0, Nx=32, Ny=33, beta=0.0)
    q = np.full((grid.y.size, grid.x.size), 1.0)
    # Push towards the wall: v > 0 at the top edge
    u = np.zeros_like(q)
    v = np.full_like(q, 0.5)
    # Apply one step: the wall enforces zero flux, so q should not change at
    # the wall row in a way that breaks positivity / conservation
    dq = advect_q_upwind(q, u, v, grid.dx, grid.dy)
    # Total mass change should equal zero because flow is uniform interior &
    # walls are zero-flux: the only effect is shifting q within the channel.
    total_change = dq.sum() * grid.dx * grid.dy
    assert abs(total_change) < 1.0e-12
