"""Right-hand-side tendencies for the moist shallow-water solver.

Equations (nondimensional, Vallis 2021 §3 with c = 1, g H = 1):

    u_t = -h_x   + f * v - r_m * u
    v_t = -h_y   - f * u - r_m * v
    h_t = -(u_x + v_y) - h / tau_rad + Q_ext + Q_L
    q_t = -(q*u)_x - (q*v)_y + E - C       (only when evolve_moisture is True)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import PhysicalParams
from .grid import (
    Grid,
    ddx_periodic,
    ddy_neumann,
    ddy_dirichlet_v,
    divergence,
    laplacian,
)
from .moisture import advect_q_upwind, evaporation, qsat


@dataclass
class Tendencies:
    """Container for the four prognostic tendencies."""

    du: np.ndarray
    dv: np.ndarray
    dh: np.ndarray
    dq: np.ndarray


def compute_rhs(
    u: np.ndarray,
    v: np.ndarray,
    h: np.ndarray,
    q: np.ndarray,
    grid: Grid,
    params: PhysicalParams,
    Q_ext: np.ndarray,
    Q_L: np.ndarray,
    *,
    evolve_moisture: bool,
    sponge_mask: Optional[np.ndarray] = None,
    nu_q: float = 0.0,
) -> Tendencies:
    """Evaluate `du, dv, dh, dq` at the current state.

    Parameters
    ----------
    u, v, h, q       : current 2-D fields, shape (Ny, Nx).
    grid             : channel grid.
    params           : nondimensional physical parameters.
    Q_ext, Q_L       : externally-prescribed and latent-heat forcing fields,
                       both shape (Ny, Nx).  Pass `np.zeros_like(h)` for off.
    evolve_moisture  : if False, dq is set to zero (Stage 1 dry mode).
    sponge_mask      : optional 1-D mask (Ny,) of relaxation rates.  Applied
                       to u, v, h as -mask * field; q is relaxed to its
                       saturation profile inside the sponge by the caller
                       (kept simple by leaving q in the rhs).
    nu_q             : optional weak Laplacian smoothing on q only.
    """
    dx = grid.dx
    dy = grid.dy
    f = grid.f

    # Pressure-gradient force, Coriolis, drag.
    hx = ddx_periodic(h, dx)
    hy = ddy_neumann(h, dy)

    du = -hx + f * v - params.r_m * u
    dv = -hy - f * u - params.r_m * v

    # Height equation.
    div = divergence(u, v, dx, dy)
    dh = -div - h / params.tau_rad + Q_ext + Q_L

    # Sponge layer: simple linear relaxation of u, v, h (anomaly = field - 0).
    if sponge_mask is not None:
        # Broadcast 1-D mask to (Ny, Nx).
        m = sponge_mask[:, None]
        du = du - m * u
        dv = dv - m * v
        dh = dh - m * h

    # Moisture equation.
    if evolve_moisture:
        dq = advect_q_upwind(q, u, v, dx, dy)
        dq = dq + evaporation(q, params.q_g, params.C_q)
        if params.tau_c > 0.0:
            qs = qsat(h, params.q0, params.alpha)
            dq = dq - np.maximum(q - qs, 0.0) / params.tau_c
        if nu_q > 0.0:
            dq = dq + nu_q * laplacian(q, dx, dy)
        if sponge_mask is not None:
            # Relax q-anomaly = q - q_g toward q_g inside the sponge.
            m = sponge_mask[:, None]
            dq = dq - m * (q - params.q_g)
    else:
        dq = np.zeros_like(q)

    return Tendencies(du=du, dv=dv, dh=dh, dq=dq)


def enforce_bcs(u: np.ndarray, v: np.ndarray, h: np.ndarray, q: np.ndarray) -> None:
    """Apply meridional boundary conditions in place.

        v(walls) = 0
        u, h, q  : Neumann (wall row equals first interior row)
    """
    v[0, :] = 0.0
    v[-1, :] = 0.0
    u[0, :] = u[1, :]
    u[-1, :] = u[-2, :]
    h[0, :] = h[1, :]
    h[-1, :] = h[-2, :]
    q[0, :] = q[1, :]
    q[-1, :] = q[-2, :]


__all__ = ["compute_rhs", "enforce_bcs", "Tendencies"]
