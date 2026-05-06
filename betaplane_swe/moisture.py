"""Moisture closures and flux-form upwind advection.

Implements Vallis (2021) Eqs. (2)-(4):

    q_s = q0 * exp(-alpha * h)
    C   = max(q - q_s, 0) / tau_c     (finite tau_c only; see ``dynamics.compute_rhs``)
    E   = C_q * max(q_g - q, 0)

For ``tau_c <= 0``, condensation is instantaneous: ``run_case`` clips
``q <- min(q, q_s)`` and ``_diagnose_condensation`` builds ``C`` for output.

plus a 1st-order donor-cell upwind advection scheme for q which is positive-
preserving and numerically robust for the early stages of the project.  A
higher-order TVD-limited scheme can be slotted in later behind the same
interface if needed.
"""

from __future__ import annotations

import numpy as np


def qsat(h: np.ndarray, q0: float, alpha: float) -> np.ndarray:
    """Saturation specific humidity q_s = q0 * exp(-alpha * h)."""
    return q0 * np.exp(-alpha * h)


def evaporation(q: np.ndarray, q_g: float, C_q: float) -> np.ndarray:
    """Evaporation rate `E = C_q * max(q_g - q, 0)` (Vallis 2021 Eq. 4)."""
    return C_q * np.maximum(q_g - q, 0.0)


# ---------------------------------------------------------------------------
# Flux-form donor-cell upwind advection of moisture
# ---------------------------------------------------------------------------
def advect_q_upwind(
    q: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Compute -div(q u) using 1st-order upwind donor-cell fluxes.

    Periodic in x; in y the wall fluxes are forced to zero (no normal flux)
    via Dirichlet v = 0 at the boundary.

    Returns the advective tendency dq/dt (the caller adds evaporation ``E``,
    the condensation sink when ``tau_c > 0``, and any sponge / Laplacian).

    The donor-cell fluxes are constructed at half-points:

        F_{i+1/2} = u_{i+1/2}^+ * q_i  +  u_{i+1/2}^- * q_{i+1}

    with u^+ = max(u, 0) and u^- = min(u, 0); u_{i+1/2} is approximated by
    the half-sum of the two adjacent cell-centred values.
    """
    # x-direction (periodic)
    u_face = 0.5 * (u + np.roll(u, -1, axis=1))            # u_{i+1/2}
    u_pos = np.maximum(u_face, 0.0)
    u_neg = np.minimum(u_face, 0.0)
    flux_x = u_pos * q + u_neg * np.roll(q, -1, axis=1)
    div_x = (flux_x - np.roll(flux_x, 1, axis=1)) / dx

    # y-direction with v = 0 at j = 0 and j = -1
    v_face = np.zeros((q.shape[0] + 1, q.shape[1]))
    v_face[1:-1, :] = 0.5 * (v[:-1, :] + v[1:, :])         # v_{j+1/2}
    # v_face[0] and v_face[-1] stay zero
    v_pos = np.maximum(v_face, 0.0)
    v_neg = np.minimum(v_face, 0.0)
    q_below = np.empty_like(v_face)
    q_below[1:, :] = q
    q_below[0, :] = q[0, :]                                # ghost = first row
    q_above = np.empty_like(v_face)
    q_above[:-1, :] = q
    q_above[-1, :] = q[-1, :]                              # ghost = last row
    flux_y = v_pos * q_below + v_neg * q_above
    div_y = (flux_y[1:, :] - flux_y[:-1, :]) / dy

    return -(div_x + div_y)


__all__ = [
    "qsat",
    "evaporation",
    "advect_q_upwind",
]
