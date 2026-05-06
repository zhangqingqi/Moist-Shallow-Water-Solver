"""Diagnostics: pattern centroids, propagation speed, energy, divergence."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


def kinetic_energy(u: np.ndarray, v: np.ndarray) -> float:
    """Domain-averaged kinetic energy 0.5 * mean(u^2 + v^2)."""
    return float(0.5 * np.mean(u ** 2 + v ** 2))


def field_centroid(
    field: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    threshold_frac: float = 0.5,
    Lx: Optional[float] = None,
    prev_x: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Threshold-weighted centroid of a 2-D field.

    Like `forcing.condensation_centroid` but for any positive-anomaly
    field (e.g. -h_anomaly to track the centre of a height depression).

    Points with `field <= threshold_frac * max(field)` are excluded.
    Periodic-x is handled by re-centring around `prev_x` when supplied.
    """
    Fmax = float(np.max(field))
    if Fmax <= 0.0:
        return None
    threshold = threshold_frac * Fmax
    weights = np.where(field > threshold, field - threshold, 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return None

    Y, X = np.meshgrid(y, x, indexing="ij")
    if prev_x is not None and Lx is not None:
        x_shift = X - prev_x
        x_shift = np.mod(x_shift + 0.5 * Lx, Lx) - 0.5 * Lx
        x_eff = prev_x + x_shift
    else:
        x_eff = X

    xc = float((weights * x_eff).sum() / total)
    yc = float((weights * Y).sum() / total)
    if Lx is not None:
        xc = float(np.mod(xc, Lx))
    return xc, yc


def propagation_speed(
    times: List[float],
    centers_x: List[float],
    Lx: Optional[float] = None,
) -> float:
    """Estimate dx/dt by linear regression of unwrapped x-centres versus t.

    If `Lx` is given the x-positions are first unwrapped (i.e. integer
    multiples of `Lx` are added so that consecutive samples differ by less
    than Lx/2).
    """
    t = np.asarray(times, dtype=float)
    x = np.asarray(centers_x, dtype=float)
    if Lx is not None:
        diffs = np.diff(x)
        diffs = np.mod(diffs + 0.5 * Lx, Lx) - 0.5 * Lx
        x = np.concatenate([[x[0]], x[0] + np.cumsum(diffs)])
    if t.size < 2:
        return float("nan")
    A = np.vstack([t, np.ones_like(t)]).T
    slope, _intercept = np.linalg.lstsq(A, x, rcond=None)[0]
    return float(slope)


__all__ = [
    "kinetic_energy",
    "field_centroid",
    "propagation_speed",
]
