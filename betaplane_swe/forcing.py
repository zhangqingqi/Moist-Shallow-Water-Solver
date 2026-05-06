"""External heating, condensation centroid and moving-heat templates.

References
----------
Vallis & Penn (2020), Eq. (10) — fixed Gaussian heat source on the equator.
Vallis (2021), §6.2 — coherent latent-heat source that follows the
diagnosed condensation centroid.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .config import ExtHeating, MovingHeater


# ---------------------------------------------------------------------------
# Stage 1/2 fixed external heat source (Vallis 2020 Eq. 10).
# ---------------------------------------------------------------------------
def gaussian_blob(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    x0: float,
    y0: float,
    sx: float,
    sy: float,
    amp: float,
) -> np.ndarray:
    """Anisotropic Gaussian centered at (x0, y0).

        g(x, y) = amp * exp( -((x-x0)^2 / sx^2 + (y-y0)^2 / sy^2) )
    """
    return amp * np.exp(-(((X - x0) ** 2) / (sx ** 2) + ((Y - y0) ** 2) / (sy ** 2)))


def make_ext_heating_field(
    cfg: Optional[ExtHeating],
    X: np.ndarray,
    Y: np.ndarray,
    Lx: float,
) -> np.ndarray:
    """Materialise the fixed external heating field as a (Ny, Nx) array.

    Sign convention
    ---------------
    In Vallis (2020) §2.2 the height `h` is interpreted as the lower-
    tropospheric geopotential perturbation, with `h/H ~ -dT/T0`.  A
    "positive" heat source (warm column) therefore drives `h` *down*.  We
    follow the V21 §3 convention `dh/dt + div(u) = Q_R + Q_L + Q_ext` with
    `Q_L = -gamma * C` and accept Q_ext as algebraic with the same sign,
    so a user-facing positive amplitude `cfg.amp > 0` (i.e. "heating with
    amplitude one" as written in V21 Fig. 1 caption) is mapped to a
    *negative* contribution to dh/dt:

        Q_ext(x, y) = -cfg.amp * Gaussian(x, y)

    If `cfg.x0` is None we centre the heater at Lx / 2.
    """
    if cfg is None:
        return np.zeros_like(X)
    x0 = 0.5 * Lx if cfg.x0 is None else cfg.x0
    return -gaussian_blob(X, Y, x0=x0, y0=cfg.y0, sx=cfg.sx, sy=cfg.sy, amp=cfg.amp)


# ---------------------------------------------------------------------------
# Condensation centroid diagnostic (V21 §6.2).
# ---------------------------------------------------------------------------
def condensation_centroid(
    C: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    threshold_frac: float = 0.2,
    prev: Optional[Tuple[float, float]] = None,
    Lx: Optional[float] = None,
    search_radius: Optional[float] = None,
) -> Optional[Tuple[float, float]]:
    """Smoothed centroid of the condensation field.

    The centroid is computed from points where C exceeds
    `threshold_frac * max(C)`; the threshold is robust to noisy fields.

    For periodic-x domains we centre the centroid calculation on the
    previous estimate `prev[0]` by shifting the x-coordinate before
    weighting; this handles the case where the centroid sits near the
    periodic seam and prevents averaging across the wrap-around.

    Parameters
    ----------
    C               : 2-D condensation field, shape (Ny, Nx).
    x, y            : 1-D coordinate arrays.
    threshold_frac  : keep only points where C > frac * max(C).
    prev            : optional previous (xc, yc) used to disambiguate the
                      periodic wrap.  If supplied, only points within
                      `search_radius` of `prev[0]` (in x) are considered.
    Lx              : zonal period; required if `prev` is given.
    search_radius   : optional max meridional and zonal distance from prev.

    Returns
    -------
    (xc, yc) tuple, or `None` if no point exceeds the threshold.
    """
    Cmax = float(np.max(C))
    if Cmax <= 0.0:
        return None

    threshold = threshold_frac * Cmax
    weights = np.where(C > threshold, C - threshold, 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return None

    Y, X = np.meshgrid(y, x, indexing="ij")

    # Shift x relative to prev[0] to handle periodic wrap-around.
    if prev is not None and Lx is not None:
        x_shift = X - prev[0]
        x_shift = np.mod(x_shift + 0.5 * Lx, Lx) - 0.5 * Lx
        x_eff = prev[0] + x_shift
    else:
        x_eff = X

    if search_radius is not None and prev is not None:
        mask = (np.abs(x_eff - prev[0]) <= search_radius) & (
            np.abs(Y - prev[1]) <= search_radius
        )
        weights = np.where(mask, weights, 0.0)
        total = float(weights.sum())
        if total <= 0.0:
            return None

    xc = float((weights * x_eff).sum() / total)
    yc = float((weights * Y).sum() / total)

    if Lx is not None:
        xc = float(np.mod(xc, Lx))
    return xc, yc


# ---------------------------------------------------------------------------
# Alternative tracker: argmax of an equatorially masked, smoothed C.
# ---------------------------------------------------------------------------
def condensation_max_smooth(
    C: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    band_y: float,
    sigma: float,
) -> Optional[Tuple[float, float]]:
    """Locate the heater centre at the argmax of a smoothed C inside an
    equatorial band.

    Steps (matching the user's pseudocode):

        C_search = C * (|y| <= band_y)
        C_smooth = gaussian_filter(C_search, sigma=sigma)
        (iy, ix)  = argmax(C_smooth)
        return    (x[ix], y[iy])

    The Gaussian filter wraps in x (consistent with the periodic channel)
    and uses zero-padding in y (consistent with the masked-band).  Returns
    None if every relevant entry is non-positive.
    """
    if float(np.max(C)) <= 0.0:
        return None

    # Lazy import: scipy is already in the environment.
    from scipy.ndimage import gaussian_filter

    band_mask = (np.abs(y) <= band_y).astype(C.dtype)[:, None]
    C_search = C * band_mask
    if float(C_search.max()) <= 0.0:
        return None

    C_smooth = gaussian_filter(
        C_search, sigma=sigma, mode=("constant", "wrap")
    )
    if float(C_smooth.max()) <= 0.0:
        return None
    iy, ix = np.unravel_index(int(np.argmax(C_smooth)), C_smooth.shape)
    return float(x[ix]), float(y[iy])


# ---------------------------------------------------------------------------
# Stage 3 moving-heat template (V21 §6.2).
# ---------------------------------------------------------------------------
def latent_template(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    xc: float,
    yc: float,
    cfg: MovingHeater,
    Lx: Optional[float] = None,
) -> np.ndarray:
    """Coherent latent-heating template centered on (xc, yc).

    Returns a 2-D array of shape `X.shape` with peak amplitude `cfg.Cmag`
    (a positive condensation rate envelope).  The caller forms

        Q_L = -gamma * Cmag * template

    so that latent heat release (positive condensation) drives `h` *down*,
    consistent with V20 §2.2 / V21 §3 (`Q_L = -gamma * C`).
    """
    if cfg.shape == "isotropic":
        sx = cfg.sx
        sy = cfg.sy
    elif cfg.shape == "meridional":
        sx = cfg.sx
        sy = max(cfg.sy, 2.0)
    elif cfg.shape == "zonal":
        sx = max(cfg.sx, 3.0)
        sy = cfg.sy
    else:                                       # pragma: no cover
        raise ValueError(f"unknown heating shape: {cfg.shape}")

    if Lx is not None:
        x_shift = X - xc
        x_shift = np.mod(x_shift + 0.5 * Lx, Lx) - 0.5 * Lx
    else:
        x_shift = X - xc
    return cfg.Cmag * np.exp(-((x_shift ** 2) / (sx ** 2) + ((Y - yc) ** 2) / (sy ** 2)))


__all__ = [
    "gaussian_blob",
    "make_ext_heating_field",
    "condensation_centroid",
    "condensation_max_smooth",
    "latent_template",
]
