"""Grid, finite-difference operators and sponge layer for the channel.

The channel is periodic in x and bounded in y with the boundary conditions

    v   = 0           at  y = +/- Ly/2   (impermeable wall)
    u_y = 0           at  y = +/- Ly/2   (free slip)
    h_y = 0           at  y = +/- Ly/2   (no normal-pressure-gradient)
    q_y = 0           at  y = +/- Ly/2   (no normal moisture flux)

These boundary conditions are an implementation choice (the paper text does
not pin them down); they keep the meridional walls inert for sufficiently
wide domains and are augmented by an optional sponge layer in the outer
~12% of y.

All differential operators are 2nd-order centered with the following twist
for the meridional direction: rather than maintain ghost cells we simply
zero out the wall row of v and rely on the Neumann conditions for u, h, q,
which are enforced via copy-from-neighbour at the boundary.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Grid:
    """Channel grid with periodic x and walled y.

    Attributes
    ----------
    x, y          : 1-D coordinate arrays of length Nx, Ny respectively.
    dx, dy        : grid spacing.
    X, Y          : 2-D meshgrid arrays of shape (Ny, Nx).
    f             : Coriolis array beta * Y of shape (Ny, Nx).
    """

    x: np.ndarray
    y: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    dx: float
    dy: float
    f: np.ndarray
    beta: float


def make_grid(Lx: float, Ly: float, Nx: int, Ny: int, beta: float) -> Grid:
    """Create a channel grid.

    The x array is periodic with spacing dx = Lx/Nx (so that x[Nx] would
    equal x[0] + Lx and we never store the duplicate).  The y array spans
    [-Ly/2, +Ly/2] with Ny points and spacing dy = Ly/(Ny - 1).
    """
    x = np.linspace(0.0, Lx, Nx, endpoint=False)
    y = np.linspace(-0.5 * Ly, 0.5 * Ly, Ny)
    X, Y = np.meshgrid(x, y)         # shape (Ny, Nx)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    f = beta * Y
    return Grid(x=x, y=y, X=X, Y=Y, dx=dx, dy=dy, f=f, beta=beta)


# ---------------------------------------------------------------------------
# Finite-difference operators (2-D arrays indexed [j, i] = [y-row, x-col])
# ---------------------------------------------------------------------------
def ddx_periodic(field: np.ndarray, dx: float) -> np.ndarray:
    """Second-order centered x-derivative with periodic wrap-around."""
    return (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / (2.0 * dx)


def ddy_neumann(field: np.ndarray, dy: float) -> np.ndarray:
    """Second-order centered y-derivative with one-sided ends (Neumann BC).

    Because the boundary condition is `field_y = 0` for u, h and q, the
    one-sided difference at the ends evaluates to zero if we copy the
    boundary row from its neighbour first.  We do that with `np.pad`-like
    edge replication, then take centered differences on the padded array.
    """
    out = np.empty_like(field)
    out[1:-1, :] = (field[2:, :] - field[:-2, :]) / (2.0 * dy)
    # Zero-derivative boundaries: ghost row equals first interior row.
    # Then centered difference at j=0 becomes (field[0] - field[0])/(2 dy) = 0,
    # and similarly at j=-1.  We just hardcode that here.
    out[0, :] = 0.0
    out[-1, :] = 0.0
    return out


def ddy_dirichlet_v(v: np.ndarray, dy: float) -> np.ndarray:
    """y-derivative of meridional velocity with Dirichlet BC v = 0.

    Standard centered differences interior; one-sided at the walls so we
    don't reach into ghost cells, but with v[0] = v[-1] = 0 enforced.
    """
    out = np.empty_like(v)
    out[1:-1, :] = (v[2:, :] - v[:-2, :]) / (2.0 * dy)
    # one-sided difference at walls (assumes v at wall is zero, which we
    # enforce explicitly elsewhere)
    out[0, :] = (v[1, :] - 0.0) / dy
    out[-1, :] = (0.0 - v[-2, :]) / dy
    return out


def divergence(u: np.ndarray, v: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Compute du/dx + dv/dy with periodic-x and v=0 wall BC."""
    return ddx_periodic(u, dx) + ddy_dirichlet_v(v, dy)


def laplacian(field: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """Periodic-x, Neumann-y Laplacian.

    Used for optional weak smoothing of moisture; not part of the physics.
    """
    fxx = (np.roll(field, -1, axis=1) - 2.0 * field + np.roll(field, 1, axis=1)) / (dx * dx)
    fyy = np.empty_like(field)
    fyy[1:-1, :] = (field[2:, :] - 2.0 * field[1:-1, :] + field[:-2, :]) / (dy * dy)
    fyy[0, :] = (field[1, :] - field[0, :]) / (dy * dy)
    fyy[-1, :] = (field[-2, :] - field[-1, :]) / (dy * dy)
    return fxx + fyy


# ---------------------------------------------------------------------------
# Sponge layer
# ---------------------------------------------------------------------------
def make_sponge(y: np.ndarray, frac: float, strength: float) -> np.ndarray:
    """Raised-cosine sponge mask on a 1-D y array.

    Returns a 1-D array `mask(y)` that is zero in the interior and rises
    smoothly to `strength` (units of inverse time) at the meridional walls.

    Parameters
    ----------
    y        : 1-D y coordinate, shape (Ny,).
    frac     : fraction of half-domain occupied by the sponge (0 < frac < 0.5).
    strength : maximum relaxation rate at the wall.
    """
    Ly = y[-1] - y[0]
    half = 0.5 * Ly
    yabs = np.abs(y - 0.5 * (y[0] + y[-1]))
    inner_edge = (1.0 - frac) * half
    rel = (yabs - inner_edge) / (half - inner_edge)
    rel = np.clip(rel, 0.0, 1.0)
    # raised cosine: 0 at rel=0, 1 at rel=1
    return strength * 0.5 * (1.0 - np.cos(np.pi * rel))


__all__ = [
    "Grid",
    "make_grid",
    "ddx_periodic",
    "ddy_neumann",
    "ddy_dirichlet_v",
    "divergence",
    "laplacian",
    "make_sponge",
]
