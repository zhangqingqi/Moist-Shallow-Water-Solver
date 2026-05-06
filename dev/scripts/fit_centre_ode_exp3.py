#!/usr/bin/env python3
"""Fit the two-centre ODE to an exp3_long NetCDF and stress-test the model.

Toy model (Vallis):
    dXp/dt = k1 * (Xc - Xp)
    dXc/dt = k2 * (Xp + dX - Xc)

Implies a clean scalar lag equation
    delta = Xc - Xp
    d delta /dt = k2 * dX  -  (k1 + k2) * delta
                = a        -  b * delta
which removes the common translational drift and is the cleanest test:
plot d delta /dt vs delta -- the toy model is good only if the points
collapse onto a single descending straight line.

This script supports several ways to define Xp and Xc, so we can check
whether the conclusion is sensitive to the centroid definition.

Xp methods (precipitation / dynamic centre):
    div          y-Gaussian-weighted x-centroid of max(-div(u), 0)   [default]
    div_eq       equator-only (y=0 row) x-centroid of max(-div(u), 0)
    div_argmax   argmax in x of y-Gaussian-weighted max(-div(u), 0)
    QL           y-Gaussian-weighted x-centroid of Q_L (the heater)
    negh         y-Gaussian-weighted x-centroid of max(-h, 0)
    stored_negh  pre-saved center_h_x from the NetCDF (threshold-cut 2-D
                 centroid of -h with previous-frame anchoring; matches the
                 curve drawn in figures/.../center_track.png)

Xc methods (moisture / convection centre):
    C            y-Gaussian-weighted x-centroid of C                  [default]
    C_eq         equator-only x-centroid of C
    C_argmax     argmax in x of y-Gaussian-weighted C
    qpos         y-Gaussian-weighted x-centroid of max(q - q.mean(t), 0)
    Cpow2        y-Gaussian-weighted x-centroid of C**2 (sharpens)
    stored_C     pre-saved center_C_x from the NetCDF (threshold-cut 2-D
                 centroid of C with previous-frame anchoring)

Centroids are computed periodic-aware via the phase / first-circular-moment
formula  X = atan2(sum w sin t, sum w cos t) * Lx/(2 pi)  with t = 2 pi x / Lx,
then unwrapped across time so derivatives are well-defined.

Usage:
    python scripts/fit_centre_ode_exp3.py \
        --nc output/exp3_long_R5_maxsmooth.nc \
        --xp-method div --xc-method C
    python scripts/fit_centre_ode_exp3.py --nc <nc> --sweep
"""

from __future__ import annotations

import os
import sys
from itertools import product
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.animation import FuncAnimation, PillowWriter

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from betaplane_swe.grid import divergence  # noqa: E402


# ---------------------------------------------------------------------------
# Periodic centroid and small numerical helpers
# ---------------------------------------------------------------------------
def periodic_centroid_x(x: np.ndarray, w_x: np.ndarray, Lx: float) -> float:
    """Phase-based 1-D centroid on a periodic axis [0, Lx)."""
    w = np.maximum(w_x, 0.0)
    sw = float(np.sum(w))
    if sw <= 1e-30 or not np.isfinite(sw):
        return float("nan")
    theta = 2.0 * np.pi * x / Lx
    s = float(np.sum(w * np.sin(theta)))
    c = float(np.sum(w * np.cos(theta)))
    if s == 0.0 and c == 0.0:
        return float("nan")
    phi = np.arctan2(s, c)
    if phi < 0.0:
        phi += 2.0 * np.pi
    return phi * Lx / (2.0 * np.pi)


def unwrap_periodic(x: np.ndarray, Lx: float) -> np.ndarray:
    """Turn a sequence of positions in [0, Lx) into a continuous track."""
    x = np.asarray(x, dtype=float).copy()
    for i in range(1, len(x)):
        if not np.isfinite(x[i]) or not np.isfinite(x[i - 1]):
            continue
        dx = x[i] - x[i - 1]
        dx = (dx + 0.5 * Lx) % Lx - 0.5 * Lx
        x[i] = x[i - 1] + dx
    return x


def fill_nan_linear_1d(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float).copy()
    n = y.size
    t = np.arange(n, dtype=float)
    m = np.isfinite(y)
    if m.sum() == 0 or m.sum() == n:
        return y
    y[~m] = np.interp(t[~m], t[m], y[m])
    return y


def central_diff(y: np.ndarray, dt: float) -> np.ndarray:
    out = np.full_like(y, np.nan, dtype=float)
    for k in range(1, y.size - 1):
        a = y[k - 1]
        b = y[k + 1]
        if np.isfinite(a) and np.isfinite(b):
            out[k] = (b - a) / (2.0 * dt)
    return out


# ---------------------------------------------------------------------------
# Profile builders.  Each returns a 1-D weight w(x) so the centroid step is
# the same for every method.  Argmax-based methods short-circuit and return
# (x_position, None).
# ---------------------------------------------------------------------------
def _gauss_y_weights(y: np.ndarray, sigma_y: float) -> np.ndarray:
    wy = np.exp(-0.5 * (y / max(sigma_y, 1e-6)) ** 2)
    s = float(wy.sum())
    if s <= 0.0:
        raise ValueError("zero meridional weight sum")
    return wy / s


def _eq_index(y: np.ndarray) -> int:
    return int(np.argmin(np.abs(y)))


def _y_gauss_collapse(field2d: np.ndarray, wy_norm: np.ndarray) -> np.ndarray:
    return (field2d * wy_norm[:, None]).sum(axis=0)


def profile_xp(
    method: str,
    *,
    u: np.ndarray,
    v: np.ndarray,
    h: np.ndarray,
    Q_L: np.ndarray,
    y: np.ndarray,
    dx: float,
    dy: float,
    sigma_y: float,
) -> tuple[np.ndarray | None, int | None]:
    wy = _gauss_y_weights(y, sigma_y)
    if method == "div":
        f = np.maximum(-divergence(u, v, dx, dy), 0.0)
        return _y_gauss_collapse(f, wy), None
    if method == "div_eq":
        j = _eq_index(y)
        f = np.maximum(-divergence(u, v, dx, dy), 0.0)
        return f[j, :].copy(), None
    if method == "div_argmax":
        f = np.maximum(-divergence(u, v, dx, dy), 0.0)
        prof = _y_gauss_collapse(f, wy)
        return prof, int(np.argmax(prof))
    if method == "QL":
        return _y_gauss_collapse(np.asarray(Q_L), wy), None
    if method == "negh":
        f = np.maximum(-np.asarray(h), 0.0)
        return _y_gauss_collapse(f, wy), None
    raise ValueError(f"unknown xp method: {method}")


def profile_xc(
    method: str,
    *,
    C: np.ndarray,
    q: np.ndarray,
    q_mean: float,
    y: np.ndarray,
    sigma_y: float,
) -> tuple[np.ndarray | None, int | None]:
    wy = _gauss_y_weights(y, sigma_y)
    if method == "C":
        return _y_gauss_collapse(C, wy), None
    if method == "C_eq":
        j = _eq_index(y)
        return C[j, :].copy(), None
    if method == "C_argmax":
        prof = _y_gauss_collapse(C, wy)
        return prof, int(np.argmax(prof))
    if method == "qpos":
        return _y_gauss_collapse(np.maximum(q - q_mean, 0.0), wy), None
    if method == "Cpow2":
        return _y_gauss_collapse(C * C, wy), None
    raise ValueError(f"unknown xc method: {method}")


XP_METHODS = ("div", "div_eq", "div_argmax", "QL", "negh", "stored_negh")
XC_METHODS = ("C", "C_eq", "C_argmax", "qpos", "Cpow2", "stored_C")


# ---------------------------------------------------------------------------
# Robust regressions
# ---------------------------------------------------------------------------
def _robust_sigma(resid: np.ndarray) -> float:
    med = float(np.median(resid))
    mad = float(np.median(np.abs(resid - med)))
    sig = 1.4826 * mad if mad > 1e-14 else float(np.std(resid) + 1e-15)
    return max(sig, 1e-15)


def fit_through_origin_outliers(z, y, thresh, max_iter):
    z = np.asarray(z, float).ravel()
    y = np.asarray(y, float).ravel()
    n = z.size
    good = np.isfinite(z) & np.isfinite(y)
    inlier = np.zeros(n, dtype=bool)
    if good.sum() < 4:
        return float("nan"), inlier, float("nan")
    idx = np.nonzero(good)[0]
    zg, yg = z[good], y[good]
    ok = np.ones(zg.size, dtype=bool)
    k = float("nan")
    for _ in range(max_iter):
        zz, yy = zg[ok], yg[ok]
        if zz.size < 4:
            break
        den = float(np.dot(zz, zz))
        if den <= 0:
            break
        k = float(np.dot(zz, yy) / den)
        r = yy - k * zz
        sig = _robust_sigma(r)
        keep = np.abs(r) <= thresh * sig
        if keep.all():
            break
        loc = np.where(ok)[0]
        ok[loc[~keep]] = False
    zz, yy = zg[ok], yg[ok]
    if zz.size < 2 or float(np.dot(zz, zz)) <= 0:
        return float("nan"), inlier, float("nan")
    k = float(np.dot(zz, yy) / float(np.dot(zz, zz)))
    mse = float(np.mean((yy - k * zz) ** 2))
    inlier[idx[ok]] = True
    return k, inlier, mse


def fit_affine_outliers(z, y, thresh, max_iter):
    """y ~ b z + a."""
    z = np.asarray(z, float).ravel()
    y = np.asarray(y, float).ravel()
    n = z.size
    good = np.isfinite(z) & np.isfinite(y)
    inlier = np.zeros(n, dtype=bool)
    if good.sum() < 4:
        return float("nan"), float("nan"), inlier, float("nan")
    idx = np.nonzero(good)[0]
    zg, yg = z[good], y[good]
    ok = np.ones(zg.size, dtype=bool)
    b = a = float("nan")
    for _ in range(max_iter):
        zz, yy = zg[ok], yg[ok]
        if zz.size < 4:
            break
        A = np.vstack([zz, np.ones_like(zz)]).T
        coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
        b, a = float(coef[0]), float(coef[1])
        r = yy - (b * zz + a)
        sig = _robust_sigma(r)
        keep = np.abs(r) <= thresh * sig
        if keep.all():
            break
        loc = np.where(ok)[0]
        ok[loc[~keep]] = False
    zz, yy = zg[ok], yg[ok]
    if zz.size < 3:
        return float("nan"), float("nan"), inlier, float("nan")
    A = np.vstack([zz, np.ones_like(zz)]).T
    coef, *_ = np.linalg.lstsq(A, yy, rcond=None)
    b, a = float(coef[0]), float(coef[1])
    mse = float(np.mean((yy - (b * zz + a)) ** 2))
    inlier[idx[ok]] = True
    return b, a, inlier, mse


# ---------------------------------------------------------------------------
# End-to-end Xp/Xc time series for a chosen pair of methods
# ---------------------------------------------------------------------------
def compute_centres(
    ds: xr.Dataset,
    *,
    xp_method: str,
    xc_method: str,
    sigma_y: float,
) -> tuple[np.ndarray, np.ndarray]:
    Lx = float(ds.attrs["Lx"])
    dx = float(ds.attrs["dx"])
    dy = float(ds.attrs["dy"])
    x = ds.x.values.astype(float)
    y = ds.y.values.astype(float)
    nt = ds.time.size
    xp_raw = np.full(nt, np.nan)
    xc_raw = np.full(nt, np.nan)

    Q_L_avail = "Q_L" in ds

    # Stored-centroid short-circuit: pull straight from NetCDF, then unwrap.
    if xp_method == "stored_negh":
        if "center_h_x" not in ds:
            raise ValueError("NetCDF lacks center_h_x; rerun the case with diagnostics on")
        xp_raw = ds["center_h_x"].values.astype(float)
    if xc_method == "stored_C":
        if "center_C_x" not in ds:
            raise ValueError("NetCDF lacks center_C_x; rerun the case with diagnostics on")
        xc_raw = ds["center_C_x"].values.astype(float)

    skip_xp_loop = xp_method == "stored_negh"
    skip_xc_loop = xc_method == "stored_C"

    if skip_xp_loop and skip_xc_loop:
        xp = unwrap_periodic(fill_nan_linear_1d(xp_raw), Lx)
        xc = unwrap_periodic(fill_nan_linear_1d(xc_raw), Lx)
        return xp, xc

    for k in range(nt):
        u = ds.u.isel(time=k).values
        v = ds.v.isel(time=k).values
        h = ds.h.isel(time=k).values
        C = ds.C.isel(time=k).values
        q = ds.q.isel(time=k).values if "q" in ds else np.zeros_like(C)
        Q_L = ds.Q_L.isel(time=k).values if Q_L_avail else np.zeros_like(C)
        q_mean = float(np.nanmean(q))

        if not skip_xp_loop:
            prof_p, idx_p = profile_xp(
                xp_method,
                u=u, v=v, h=h, Q_L=Q_L,
                y=y, dx=dx, dy=dy, sigma_y=sigma_y,
            )
            if idx_p is not None:
                xp_raw[k] = float(x[idx_p])
            else:
                xp_raw[k] = periodic_centroid_x(x, prof_p, Lx)
        if not skip_xc_loop:
            prof_c, idx_c = profile_xc(
                xc_method,
                C=C, q=q, q_mean=q_mean,
                y=y, sigma_y=sigma_y,
            )
            if idx_c is not None:
                xc_raw[k] = float(x[idx_c])
            else:
                xc_raw[k] = periodic_centroid_x(x, prof_c, Lx)

    xp = unwrap_periodic(fill_nan_linear_1d(xp_raw), Lx)
    xc = unwrap_periodic(fill_nan_linear_1d(xc_raw), Lx)
    return xp, xc


# ---------------------------------------------------------------------------
# Steady-state fit (recommended).  In the propagating quasi-steady regime
# the toy ODE has the linear solution
#     X_P(t) = X0 + V t,    X_C(t) = X0 + delta_inf + V t
# with
#     V         = k1 k2 dX / (k1 + k2)
#     delta_inf = k2 dX / (k1 + k2)
# so   k1 = V / delta_inf   (directly extractable),   k2 dX = delta_inf (k1+k2).
# We jointly fit a common slope V and two intercepts X0_P, X0_C, then derive
# k1 from V/delta.
# ---------------------------------------------------------------------------
def fit_steady_state(
    times: np.ndarray,
    xp: np.ndarray,
    xc: np.ndarray,
    *,
    tlo: float,
    thi: float,
):
    mask = (times > tlo) & (times < thi) & np.isfinite(xp) & np.isfinite(xc)
    t = times[mask]
    xpw = xp[mask]
    xcw = xc[mask]
    n = t.size
    if n < 3:
        return None

    # Independent linear fits (sanity check)
    sp_p, b_p = np.polyfit(t, xpw, 1)
    sp_c, b_c = np.polyfit(t, xcw, 1)

    # Joint fit: shared slope V, two intercepts X0_P, X0_C.
    # Stack rows: [1 0 t; 0 1 t] * [X0_P, X0_C, V]^T = [xp; xc].
    A = np.zeros((2 * n, 3))
    A[:n, 0] = 1.0
    A[n:, 1] = 1.0
    A[:n, 2] = t
    A[n:, 2] = t
    rhs = np.concatenate([xpw, xcw])
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    X0_P, X0_C, V = float(sol[0]), float(sol[1]), float(sol[2])
    res_p = xpw - (X0_P + V * t)
    res_c = xcw - (X0_C + V * t)
    rms_p = float(np.sqrt(np.mean(res_p ** 2)))
    rms_c = float(np.sqrt(np.mean(res_c ** 2)))

    # Two estimates of the steady offset:
    #   1) extrapolated intercept difference X0_C - X0_P
    #   2) time-mean of (xc - xp) inside the window
    delta_extrap = X0_C - X0_P
    delta_mean = float(np.mean(xcw - xpw))
    delta_std = float(np.std(xcw - xpw))

    # k1 from steady relation V = k1 * delta.  Use the time-mean delta
    # (more robust than the extrapolated intercept).
    k1 = V / delta_mean if abs(delta_mean) > 1e-12 else float("nan")

    # R^2 of the joint linear model
    ss_res = float(np.sum(res_p ** 2) + np.sum(res_c ** 2))
    yall = np.concatenate([xpw, xcw])
    ss_tot = float(np.sum((yall - np.mean(yall)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return dict(
        mask=mask, t=t, xp=xpw, xc=xcw,
        slope_p_indep=float(sp_p), int_p_indep=float(b_p),
        slope_c_indep=float(sp_c), int_c_indep=float(b_c),
        V=V, X0_P=X0_P, X0_C=X0_C,
        delta_extrap=delta_extrap, delta_mean=delta_mean,
        delta_std=delta_std,
        rms_p=rms_p, rms_c=rms_c,
        k1=k1, r2=r2,
        n=n,
    )


def plot_steady_fit(out_path, times, xp, xc, steady, label):
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.5),
                             gridspec_kw={"height_ratios": [2.0, 1.0]},
                             sharex=True)
    ax = axes[0]
    m = np.isfinite(xp) & np.isfinite(xc)
    ax.plot(times[m], xp[m], color="C0", lw=1.6, label=r"$X_P$ PDE")
    ax.plot(times[m], xc[m], color="C1", lw=1.6, label=r"$X_C$ PDE")
    t = steady["t"]
    V = steady["V"]
    X0_P = steady["X0_P"]
    X0_C = steady["X0_C"]
    ax.plot(t, X0_P + V * t, "--", color="C0", lw=1.4,
            label=rf"$X_P^{{\rm fit}} = {X0_P:.3f}+{V:.4f}\,t$")
    ax.plot(t, X0_C + V * t, "--", color="C1", lw=1.4,
            label=rf"$X_C^{{\rm fit}} = {X0_C:.3f}+{V:.4f}\,t$")
    ax.axvspan(t[0], t[-1], color="gray", alpha=0.1, label="fit window")
    # X0 anchor points
    ax.axhline(X0_P, color="C0", lw=0.5, alpha=0.4)
    ax.axhline(X0_C, color="C1", lw=0.5, alpha=0.4)
    ax.set_ylabel(r"position ($L_d$, unwrapped)")
    ax.set_title(
        f"steady-state fit ({label})\n"
        rf"$V={V:.4f}$  $\delta_\infty={steady['delta_mean']:.3f}\pm{steady['delta_std']:.3f}$  "
        rf"$k_1=V/\delta_\infty={steady['k1']:.4f}$  "
        rf"residual RMS: $X_P$={steady['rms_p']:.3f}, $X_C$={steady['rms_c']:.3f}"
    )
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)

    axb = axes[1]
    res_p = xp - (X0_P + V * times)
    res_c = xc - (X0_C + V * times)
    axb.plot(times, res_p, color="C0", lw=1.0, label=r"$X_P - $ fit")
    axb.plot(times, res_c, color="C1", lw=1.0, label=r"$X_C - $ fit")
    axb.axhline(0, color="k", lw=0.5)
    axb.axvspan(t[0], t[-1], color="gray", alpha=0.1)
    axb.set_xlabel(r"$t$ ($T_0$)")
    axb.set_ylabel("residual ($L_d$)")
    axb.legend(loc="best", fontsize=8)
    axb.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fits (lag-equation, two-equation derivative-based)
# ---------------------------------------------------------------------------
def fit_lag_equation(
    times: np.ndarray,
    xp: np.ndarray,
    xc: np.ndarray,
    *,
    tlo: float,
    thi: float,
    no_outliers: bool,
    thresh: float,
    max_iter: int,
):
    """Fit  d(delta)/dt = a - b * delta  ;  delta = xc - xp."""
    delta = xc - xp
    dt = float(times[1] - times[0])
    ddelta = central_diff(delta, dt)
    mask = (
        (times > tlo)
        & (times < thi)
        & np.isfinite(delta)
        & np.isfinite(ddelta)
        & (times > times[0] + dt)
        & (times < times[-1] - dt)
    )
    Z = delta[mask]
    Y = ddelta[mask]
    nfit = int(Z.size)

    if no_outliers:
        m = np.isfinite(Z) & np.isfinite(Y)
        # y = -b z + a
        A = np.vstack([Z[m], np.ones(m.sum())]).T
        coef, *_ = np.linalg.lstsq(A, Y[m], rcond=None)
        slope, a = float(coef[0]), float(coef[1])
        b = -slope
        mse = float(np.mean((Y[m] - (slope * Z[m] + a)) ** 2))
        inl = np.zeros_like(Z, bool)
        inl[m] = True
    else:
        slope, a, inl, mse = fit_affine_outliers(Z, Y, thresh, max_iter)
        b = -slope

    return dict(
        delta=delta,
        ddelta=ddelta,
        mask=mask,
        Z=Z,
        Y=Y,
        slope=slope,
        intercept=a,
        b=b,
        mse_lag=mse,
        inlier=inl,
        nfit=nfit,
        n_inlier=int(inl.sum()),
    )


def fit_two_equations(
    times: np.ndarray,
    xp: np.ndarray,
    xc: np.ndarray,
    *,
    tlo: float,
    thi: float,
    no_outliers: bool,
    thresh: float,
    max_iter: int,
):
    dt = float(times[1] - times[0])
    dXp = central_diff(xp, dt)
    dXc = central_diff(xc, dt)
    mask = (
        (times > tlo) & (times < thi)
        & np.isfinite(dXp) & np.isfinite(dXc)
        & np.isfinite(xp) & np.isfinite(xc)
        & (times > times[0] + dt)
        & (times < times[-1] - dt)
    )
    Zp = (xc - xp)[mask]
    Yp = dXp[mask]
    Zc = (xp - xc)[mask]
    Yc = dXc[mask]
    if no_outliers:
        m = np.isfinite(Zp) & np.isfinite(Yp)
        den = float(np.dot(Zp[m], Zp[m]))
        k1 = float(np.dot(Zp[m], Yp[m]) / den) if den > 0 else float("nan")
        mse_p = float(np.mean((Yp[m] - k1 * Zp[m]) ** 2))
        inl1 = np.zeros_like(Zp, bool); inl1[m] = True

        m = np.isfinite(Zc) & np.isfinite(Yc)
        A = np.vstack([Zc[m], np.ones(m.sum())]).T
        coef, *_ = np.linalg.lstsq(A, Yc[m], rcond=None)
        k2, ai = float(coef[0]), float(coef[1])
        mse_c = float(np.mean((Yc[m] - (k2 * Zc[m] + ai)) ** 2))
        inl2 = np.zeros_like(Zc, bool); inl2[m] = True
    else:
        k1, inl1, mse_p = fit_through_origin_outliers(Zp, Yp, thresh, max_iter)
        k2, ai, inl2, mse_c = fit_affine_outliers(Zc, Yc, thresh, max_iter)
    dX = ai / k2 if np.isfinite(k2) and abs(k2) > 1e-12 else float("nan")
    V_pred = k1 * k2 / (k1 + k2) * dX if all(np.isfinite([k1, k2, dX])) else float("nan")
    return dict(
        Zp=Zp, Yp=Yp, Zc=Zc, Yc=Yc,
        inl1=inl1, inl2=inl2,
        k1=k1, k2=k2, a=ai, dX=dX,
        mse_p=mse_p, mse_c=mse_c, V_pred=V_pred,
    )


def lin_slope(tt, xx, tlo, thi):
    m = (tt > tlo) & (tt < thi) & np.isfinite(xx)
    if m.sum() < 3:
        return float("nan")
    p = np.polyfit(tt[m], xx[m], 1)
    return float(p[0])


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_lag_scatter(out_path, lag, label):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    Z, Y = lag["Z"], lag["Y"]
    inl = lag["inlier"]
    ax.scatter(Z[~inl], Y[~inl], s=14, alpha=0.35, c="gray", label="rejected")
    ax.scatter(Z[inl], Y[inl], s=20, alpha=0.8, c="C2", label="inliers")
    zz = np.linspace(np.nanmin(Z), np.nanmax(Z), 50)
    a = lag["intercept"]
    slope = lag["slope"]
    b = lag["b"]
    ax.plot(zz, slope * zz + a, "r-", lw=2,
            label=rf"$\dot\delta = {a:.4f} - {b:.4f}\,\delta$")
    ax.axhline(0.0, color="k", lw=0.5, alpha=0.5)
    ax.axvline(0.0, color="k", lw=0.5, alpha=0.5)
    ax.set_xlabel(r"$\delta = X_C - X_P$")
    ax.set_ylabel(r"$\dot\delta$")
    ax.set_title(
        f"lag equation test ({label})\n"
        rf"MSE={lag['mse_lag']:.2e}  "
        rf"({lag['n_inlier']}/{lag['nfit']} pts)"
    )
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_two_eq_scatter(out_path, two, label):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    Zp, Yp = two["Zp"], two["Yp"]
    Zc, Yc = two["Zc"], two["Yc"]
    inl1, inl2 = two["inl1"], two["inl2"]
    k1, k2, a = two["k1"], two["k2"], two["a"]
    axes[0].scatter(Zp[~inl1], Yp[~inl1], s=14, alpha=0.35, c="gray")
    axes[0].scatter(Zp[inl1], Yp[inl1], s=18, alpha=0.8, c="C0", label="inliers")
    zz = np.linspace(np.nanmin(Zp), np.nanmax(Zp), 50)
    axes[0].plot(zz, k1 * zz, "r-", lw=2, label=rf"$k_1={k1:.4f}$")
    axes[0].set_xlabel(r"$X_C-X_P$"); axes[0].set_ylabel(r"$\dot X_P$")
    axes[0].set_title(rf"$\dot X_P=k_1(X_C-X_P)$  MSE={two['mse_p']:.2e}")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)

    axes[1].scatter(Zc[~inl2], Yc[~inl2], s=14, alpha=0.35, c="gray")
    axes[1].scatter(Zc[inl2], Yc[inl2], s=18, alpha=0.8, c="C1", label="inliers")
    zz = np.linspace(np.nanmin(Zc), np.nanmax(Zc), 50)
    axes[1].plot(zz, k2 * zz + a, "r-", lw=2,
                 label=rf"$k_2={k2:.4f}$  $a={a:.4f}$")
    axes[1].set_xlabel(r"$X_P-X_C$"); axes[1].set_ylabel(r"$\dot X_C$")
    axes[1].set_title(rf"$\dot X_C=k_2(X_P-X_C)+k_2\Delta X$  MSE={two['mse_c']:.2e}")
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
    fig.suptitle(f"two-equation regressions ({label})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_pde_vs_ode(out_path, times, xp, xc, t_ode, xp_ode, xc_ode,
                    tlo, thi, label, k1, k2, dX, V_pred,
                    mse_p, mse_c, mse_lag):
    fig, ax = plt.subplots(figsize=(9, 5))
    m = np.isfinite(xp) & np.isfinite(xc)
    ax.plot(times[m], xp[m], color="C0", lw=1.8, label=r"$X_P$ PDE")
    ax.plot(times[m], xc[m], color="C1", lw=1.8, label=r"$X_C$ PDE")
    ax.plot(t_ode, xp_ode, "--", color="C0", lw=1.2, alpha=0.85, label=r"$X_P$ ODE")
    ax.plot(t_ode, xc_ode, "--", color="C1", lw=1.2, alpha=0.85, label=r"$X_C$ ODE")
    ax.axvspan(tlo, thi, color="gray", alpha=0.15, label="fit window")
    ax.set_xlabel(r"$t$ ($T_0$)")
    ax.set_ylabel(r"position ($L_d$, unwrapped)")
    ax.set_title(
        rf"{label}: $k_1={k1:.4f}$, $k_2={k2:.4f}$, $\Delta X={dX:.4f}$, $V={V_pred:.4f}$"
        + "\n" +
        rf"MSE: $\dot X_P$={mse_p:.2e}  $\dot X_C$={mse_c:.2e}  $\dot\delta$={mse_lag:.2e}"
    )
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_offset_timeseries(out_path, times, xp, xc, dX, tlo, thi, label):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(times, xc - xp, lw=1.2, color="purple")
    ax.axvspan(tlo, thi, color="gray", alpha=0.15)
    ax.axhline(dX, color="k", ls="--", label=rf"fitted $\Delta X={dX:.4f}$")
    ax.set_xlim(0, float(times[-1]))
    ax.set_xlabel(r"$t$ ($T_0$)")
    ax.set_ylabel(r"$\delta_{\mathrm{inst}} = X_C-X_P$")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title(f"instantaneous lag ({label})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Sweep mode
# ---------------------------------------------------------------------------
def run_sweep(
    ds: xr.Dataset,
    times: np.ndarray,
    *,
    sigma_y: float,
    tlo: float,
    thi: float,
    no_outliers: bool,
    thresh: float,
    max_iter: int,
    outdir: str,
    label_prefix: str,
):
    rows = []
    for xp_m, xc_m in product(XP_METHODS, XC_METHODS):
        try:
            xp, xc = compute_centres(
                ds, xp_method=xp_m, xc_method=xc_m, sigma_y=sigma_y,
            )
            lag = fit_lag_equation(
                times, xp, xc,
                tlo=tlo, thi=thi,
                no_outliers=no_outliers, thresh=thresh, max_iter=max_iter,
            )
            two = fit_two_equations(
                times, xp, xc,
                tlo=tlo, thi=thi,
                no_outliers=no_outliers, thresh=thresh, max_iter=max_iter,
            )
            r2_lag = _r2_from_resid(lag["Y"][lag["inlier"]],
                                    lag["slope"] * lag["Z"][lag["inlier"]] + lag["intercept"])
            steady = fit_steady_state(times, xp, xc, tlo=tlo, thi=thi)
            rows.append(dict(
                xp=xp_m, xc=xc_m,
                k1=two["k1"], k2=two["k2"], dX=two["dX"],
                V_pred=two["V_pred"],
                mse_p=two["mse_p"], mse_c=two["mse_c"],
                mse_lag=lag["mse_lag"],
                R2_lag=r2_lag,
                b_lag=lag["b"], a_lag=lag["intercept"],
                n_in_lag=lag["n_inlier"], n_fit=lag["nfit"],
                V_steady=steady["V"] if steady else float("nan"),
                delta_steady=steady["delta_mean"] if steady else float("nan"),
                k1_steady=steady["k1"] if steady else float("nan"),
                R2_steady=steady["r2"] if steady else float("nan"),
                rms_p_steady=steady["rms_p"] if steady else float("nan"),
                rms_c_steady=steady["rms_c"] if steady else float("nan"),
            ))
        except Exception as e:
            rows.append(dict(
                xp=xp_m, xc=xc_m, error=str(e)[:60],
                k1=float("nan"), k2=float("nan"), dX=float("nan"),
                V_pred=float("nan"),
                mse_p=float("nan"), mse_c=float("nan"),
                mse_lag=float("nan"),
                R2_lag=float("nan"),
                b_lag=float("nan"), a_lag=float("nan"),
                n_in_lag=0, n_fit=0,
                V_steady=float("nan"), delta_steady=float("nan"),
                k1_steady=float("nan"), R2_steady=float("nan"),
                rms_p_steady=float("nan"), rms_c_steady=float("nan"),
            ))
    # rank by R^2 of the steady-state linear fit (primary criterion)
    valid = [r for r in rows if np.isfinite(r["R2_steady"])]
    valid.sort(key=lambda r: -r["R2_steady"])

    summary_path = os.path.join(outdir, "centre_ode_sweep.txt")
    csv_path = os.path.join(outdir, "centre_ode_sweep.csv")
    header = ("xp_method", "xc_method",
              "V_steady", "delta_steady", "k1_steady", "R2_steady",
              "rmsP_steady", "rmsC_steady",
              "k1_deriv", "k2_deriv", "DeltaX_deriv", "V_pred_deriv",
              "MSE_lag", "R2_lag", "n_fit")
    with open(summary_path, "w") as f:
        f.write(f"sweep over Xp x Xc methods   ({label_prefix})\n")
        f.write(f"window {tlo} < t < {thi}    sigma_y={sigma_y}\n")
        f.write("primary metric: R^2_steady (joint linear fit of X_P, X_C with shared slope V).\n")
        f.write("k1_steady = V/delta is the steady-state estimate of k1 (no derivative noise).\n\n")
        f.write(("{:>10s} {:>10s} " + "{:>12s} " * 13 + "\n").format(*header))
        f.write("-" * 190 + "\n")
        for r in rows:
            f.write(
                "{:>10s} {:>10s} {:>12.5g} {:>12.5g} {:>12.5g} {:>12.5f} "
                "{:>12.4e} {:>12.4e} "
                "{:>12.5g} {:>12.5g} {:>12.5g} {:>12.5g} "
                "{:>12.4e} {:>12.5f} {:>12d}\n".format(
                    r["xp"], r["xc"],
                    r["V_steady"], r["delta_steady"], r["k1_steady"], r["R2_steady"],
                    r["rms_p_steady"], r["rms_c_steady"],
                    r["k1"], r["k2"], r["dX"], r["V_pred"],
                    r["mse_lag"], r["R2_lag"], r["n_fit"],
                )
            )
        if valid:
            best = valid[0]
            f.write("\nbest by R^2_steady:\n")
            f.write(f"  xp={best['xp']}  xc={best['xc']}  "
                    f"R2_steady={best['R2_steady']:.6f}  "
                    f"V={best['V_steady']:.4f}  "
                    f"delta={best['delta_steady']:.4f}  "
                    f"k1={best['k1_steady']:.4f}\n")
    with open(csv_path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(
                f"{r['xp']},{r['xc']},"
                f"{r['V_steady']:.6g},{r['delta_steady']:.6g},"
                f"{r['k1_steady']:.6g},{r['R2_steady']:.6f},"
                f"{r['rms_p_steady']:.6e},{r['rms_c_steady']:.6e},"
                f"{r['k1']:.6g},{r['k2']:.6g},{r['dX']:.6g},"
                f"{r['V_pred']:.6g},{r['mse_lag']:.6e},"
                f"{r['R2_lag']:.6f},{r['n_fit']}\n"
            )

    # Top-4 method pairs by R^2_steady -> steady-state linear fit overlays.
    if valid:
        top = valid[: min(4, len(valid))]
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        for ax, r in zip(axes.ravel(), top):
            xp, xc = compute_centres(
                ds, xp_method=r["xp"], xc_method=r["xc"], sigma_y=sigma_y,
            )
            steady = fit_steady_state(times, xp, xc, tlo=tlo, thi=thi)
            m = np.isfinite(xp) & np.isfinite(xc)
            ax.plot(times[m], xp[m], color="C0", lw=1.4, label=r"$X_P$")
            ax.plot(times[m], xc[m], color="C1", lw=1.4, label=r"$X_C$")
            t = steady["t"]
            ax.plot(t, steady["X0_P"] + steady["V"] * t, "--", color="C0", lw=1.2)
            ax.plot(t, steady["X0_C"] + steady["V"] * t, "--", color="C1", lw=1.2)
            ax.axvspan(tlo, thi, color="gray", alpha=0.1)
            ax.set_title(
                f"xp={r['xp']}  xc={r['xc']}\n"
                rf"$R^2$={r['R2_steady']:.4f}  $V={r['V_steady']:.4f}$  "
                rf"$\delta={r['delta_steady']:.3f}$  $k_1={r['k1_steady']:.4f}$",
                fontsize=9,
            )
            ax.grid(alpha=0.3)
            ax.set_xlabel(r"$t$"); ax.set_ylabel(r"position ($L_d$)")
            ax.legend(fontsize=7, loc="best")
        for ax in axes.ravel()[len(top):]:
            ax.axis("off")
        fig.suptitle(
            f"top-4 method pairs by $R^2_{{\\rm steady}}$ ({label_prefix})", fontsize=11
        )
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "centre_ode_sweep_top4_steady.png"), dpi=150)
        plt.close(fig)

    return rows, valid


def _r2_from_resid(y_obs, y_pred):
    y_obs = np.asarray(y_obs)
    y_pred = np.asarray(y_pred)
    ss_res = float(np.sum((y_obs - y_pred) ** 2))
    ss_tot = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--nc",
        default=os.path.join(_ROOT, "output", "exp3_long_R5_maxsmooth.nc"),
        help="Path to Stage-3 NetCDF",
    )
    p.add_argument("--xp-method", choices=XP_METHODS, default="div")
    p.add_argument("--xc-method", choices=XC_METHODS, default="C")
    p.add_argument("--sigma-y", type=float, default=0.3)
    p.add_argument("--tlo", type=float, default=30.0)
    p.add_argument("--thi", type=float, default=100.0)
    p.add_argument("--outlier-thresh", type=float, default=3.0)
    p.add_argument("--outlier-maxiter", type=int, default=8)
    p.add_argument("--no-outliers", action="store_true")
    p.add_argument(
        "--sweep",
        action="store_true",
        help="Run all (Xp x Xc) method combinations and rank by MSE_lag.",
    )
    p.add_argument("--outdir", default=None)
    p.add_argument(
        "--no-animation",
        action="store_true",
        help="Skip the GIF animation (saves ~30s).",
    )
    args = p.parse_args()

    nc_path = os.path.abspath(args.nc)
    stem = os.path.splitext(os.path.basename(nc_path))[0]
    outdir = args.outdir or os.path.join(_ROOT, "figures", stem)
    os.makedirs(outdir, exist_ok=True)

    ds = xr.open_dataset(nc_path)
    times = ds.time.values.astype(float)

    label_prefix = stem
    if args.sweep:
        print(f"=== sweep mode ({stem}) ===")
        rows, valid = run_sweep(
            ds, times,
            sigma_y=args.sigma_y, tlo=args.tlo, thi=args.thi,
            no_outliers=args.no_outliers,
            thresh=args.outlier_thresh, max_iter=args.outlier_maxiter,
            outdir=outdir, label_prefix=label_prefix,
        )
        print("\ntop pairs by R^2_steady (higher is better):")
        for r in valid[: min(8, len(valid))]:
            print(
                f"  xp={r['xp']:>12s}  xc={r['xc']:>10s}  "
                f"R2_steady={r['R2_steady']:.4f}  "
                f"V={r['V_steady']:.4f}  "
                f"delta={r['delta_steady']:.3f}  "
                f"k1={r['k1_steady']:.4f}  "
                f"rmsP={r['rms_p_steady']:.2e} rmsC={r['rms_c_steady']:.2e}"
            )
        print(f"\nwrote {os.path.join(outdir, 'centre_ode_sweep.txt')}")
        print(f"wrote {os.path.join(outdir, 'centre_ode_sweep.csv')}")
        print(f"wrote {os.path.join(outdir, 'centre_ode_sweep_top4_steady.png')}")
        ds.close()
        return

    # Single-pair mode
    label = f"{stem}  xp={args.xp_method}  xc={args.xc_method}"
    print(f"=== {label} ===")
    print(f"  fit window {args.tlo} < t < {args.thi}, sigma_y={args.sigma_y}")
    print(f"  outlier rejection: {'off' if args.no_outliers else 'on'}")

    xp, xc = compute_centres(
        ds,
        xp_method=args.xp_method,
        xc_method=args.xc_method,
        sigma_y=args.sigma_y,
    )

    lag = fit_lag_equation(
        times, xp, xc,
        tlo=args.tlo, thi=args.thi,
        no_outliers=args.no_outliers,
        thresh=args.outlier_thresh, max_iter=args.outlier_maxiter,
    )
    two = fit_two_equations(
        times, xp, xc,
        tlo=args.tlo, thi=args.thi,
        no_outliers=args.no_outliers,
        thresh=args.outlier_thresh, max_iter=args.outlier_maxiter,
    )
    steady = fit_steady_state(times, xp, xc, tlo=args.tlo, thi=args.thi)
    V_pde_p = lin_slope(times, xp, args.tlo, args.thi)
    V_pde_c = lin_slope(times, xc, args.tlo, args.thi)
    R2_lag = _r2_from_resid(
        lag["Y"][lag["inlier"]],
        lag["slope"] * lag["Z"][lag["inlier"]] + lag["intercept"],
    )

    print()
    print("STEADY-STATE FIT  X_P = X0_P + V t,  X_C = X0_C + V t")
    if steady is None:
        print("  (insufficient data in window)")
    else:
        print(f"  V                  = {steady['V']:.6g}")
        print(f"  X0_P (intercept)   = {steady['X0_P']:.6g}")
        print(f"  X0_C (intercept)   = {steady['X0_C']:.6g}")
        print(f"  delta_extrap = X0_C - X0_P = {steady['delta_extrap']:.6g}")
        print(f"  delta_mean = <X_C - X_P>   = {steady['delta_mean']:.6g}  "
              f"(std {steady['delta_std']:.3g})")
        print(f"  k1 = V / delta_mean        = {steady['k1']:.6g}")
        print(f"  R^2 (joint linear fit)     = {steady['r2']:.6f}")
        print(f"  RMS residual: X_P = {steady['rms_p']:.4g}, "
              f"X_C = {steady['rms_c']:.4g}")
        # Initial X_P validation: linear extrapolation back to t = times[0]
        Xp_back = steady["X0_P"] + steady["V"] * float(times[0])
        Xp_obs0 = float(xp[0]) if np.isfinite(xp[0]) else float("nan")
        print(f"  X_P(t={times[0]:.1f}) extrapolated = {Xp_back:.4g}, "
              f"observed = {Xp_obs0:.4g}, diff = {Xp_back - Xp_obs0:+.4g}")
        # Limiting cases parameter ranges
        if np.isfinite(steady["k1"]) and np.isfinite(steady["delta_mean"]):
            d = steady["delta_mean"]
            V = steady["V"]
            print(f"  limiting cases (steady alone fixes k1; k2 and dX coupled):")
            print(f"    slow-Xp limit (k1 << k2):  dX -> delta = {d:.4f}, "
                  f"k2 -> infinity")
            print(f"    fast-Xp limit (k1 >> k2):  delta -> 0; this regime "
                  f"inconsistent with observed delta = {d:.4f}")
            for ratio in (1.0, 2.0, 5.0):
                k1v = steady["k1"]
                k2v = ratio * k1v
                dXv = d * (k1v + k2v) / k2v
                print(f"    if k2 = {ratio:.1f} k1 = {k2v:.4f}: "
                      f"dX = {dXv:.4f}")

    print()
    print("LAG EQUATION  d(delta)/dt = a - b * delta")
    print(f"  b = k1 + k2  = {lag['b']:.6g}")
    print(f"  a = k2 * dX  = {lag['intercept']:.6g}")
    if abs(lag["b"]) > 1e-12:
        dX_lag = lag["intercept"] / lag["b"]
        print(f"  steady-state delta = a/b = {dX_lag:.6g}")
    print(f"  MSE = {lag['mse_lag']:.6g}    R^2 = {R2_lag:.6f}")
    print(f"  inliers = {lag['n_inlier']} / {lag['nfit']}")
    print()
    print("TWO EQUATIONS")
    print(f"  k1 = {two['k1']:.6g}    MSE(dXp) = {two['mse_p']:.6g}")
    print(f"  k2 = {two['k2']:.6g}    a = {two['a']:.6g}    MSE(dXc) = {two['mse_c']:.6g}")
    print(f"  Delta X = a/k2 = {two['dX']:.6g}")
    print(f"  V_pred  = k1 k2/(k1+k2) * Delta X = {two['V_pred']:.6g}")
    print(f"  V_pde slope Xp = {V_pde_p:.6g}")
    print(f"  V_pde slope Xc = {V_pde_c:.6g}")
    consistency = abs(two["k1"] + two["k2"] - lag["b"])
    print(f"  consistency:  |k1+k2 - b_lag| = {consistency:.4e}")

    # Plots
    suffix = f"_{args.xp_method}_{args.xc_method}"
    if steady is not None:
        p_steady = os.path.join(outdir, f"centre_ode_steady_fit{suffix}.png")
        plot_steady_fit(p_steady, times, xp, xc, steady, label)
        print(f"wrote {p_steady}")
    p_lag = os.path.join(outdir, f"centre_ode_lag_scatter{suffix}.png")
    plot_lag_scatter(p_lag, lag, label)
    print(f"wrote {p_lag}")

    p_two = os.path.join(outdir, f"centre_ode_regression_scatter{suffix}.png")
    plot_two_eq_scatter(p_two, two, label)
    print(f"wrote {p_two}")

    # Integrate ODE
    try:
        from scipy.integrate import solve_ivp
    except ImportError as e:
        raise SystemExit("scipy required") from e
    t0 = args.tlo
    t1 = min(160.0, float(times[-1]))
    dt_out = float(times[1] - times[0])
    i0 = int(np.argmin(np.abs(times - t0)))
    y0 = np.array([xp[i0], xc[i0]], float)
    k1, k2, dX = two["k1"], two["k2"], two["dX"]

    def ode_rhs(_t, y):
        a, b = y
        return np.array([k1 * (b - a), k2 * (a + dX - b)], dtype=float)

    sol = solve_ivp(ode_rhs, (t0, t1), y0,
                    t_eval=np.arange(t0, t1 + 0.25 * dt_out, dt_out),
                    method="RK45", rtol=1e-6, atol=1e-8)
    if not sol.success:
        print("solve_ivp failed:", sol.message)

    p_fit = os.path.join(outdir, f"centre_ode_fit_comparison{suffix}.png")
    plot_pde_vs_ode(
        p_fit, times, xp, xc,
        sol.t, sol.y[0], sol.y[1],
        args.tlo, args.thi, label,
        k1, k2, dX, two["V_pred"],
        two["mse_p"], two["mse_c"], lag["mse_lag"],
    )
    print(f"wrote {p_fit}")

    p_off = os.path.join(outdir, f"centre_instantaneous_offset{suffix}.png")
    plot_offset_timeseries(p_off, times, xp, xc, dX, args.tlo, args.thi, label)
    print(f"wrote {p_off}")

    summary_path = os.path.join(outdir, f"centre_ode_fit_summary{suffix}.txt")
    with open(summary_path, "w") as f:
        f.write(f"centre ODE fit ({stem})\n")
        f.write(f"xp_method = {args.xp_method}    xc_method = {args.xc_method}\n")
        f.write(f"sigma_y = {args.sigma_y}\n")
        f.write(f"window {args.tlo} < t < {args.thi}\n")
        f.write(f"outlier rejection = {'off' if args.no_outliers else 'on'}\n")
        if steady is not None:
            f.write("\n[steady-state fit]  X_P = X0_P + V t,  X_C = X0_C + V t\n")
            f.write(f"  V                  = {steady['V']:.6g}\n")
            f.write(f"  X0_P               = {steady['X0_P']:.6g}\n")
            f.write(f"  X0_C               = {steady['X0_C']:.6g}\n")
            f.write(f"  delta_extrap (X0_C - X0_P) = {steady['delta_extrap']:.6g}\n")
            f.write(f"  delta_mean   (<X_C - X_P>) = {steady['delta_mean']:.6g}"
                    f"  std {steady['delta_std']:.6g}\n")
            f.write(f"  k1 = V / delta_mean = {steady['k1']:.6g}\n")
            f.write(f"  R^2_steady          = {steady['r2']:.6g}\n")
            f.write(f"  RMS residual: X_P = {steady['rms_p']:.6g}, "
                    f"X_C = {steady['rms_c']:.6g}\n")
            Xp_back = steady["X0_P"] + steady["V"] * float(times[0])
            Xp_obs0 = float(xp[0]) if np.isfinite(xp[0]) else float("nan")
            f.write(f"  X_P(t={times[0]:.1f}) extrap = {Xp_back:.6g}, "
                    f"observed = {Xp_obs0:.6g}\n")
        f.write("\n[lag equation]\n")
        f.write(f"  d(delta)/dt = a - b * delta\n")
        f.write(f"  b = k1+k2 = {lag['b']:.6g}\n")
        f.write(f"  a = k2 dX = {lag['intercept']:.6g}\n")
        f.write(f"  MSE_lag = {lag['mse_lag']:.6g}\n")
        f.write(f"  R2_lag  = {R2_lag:.6g}\n")
        f.write(f"  inliers = {lag['n_inlier']} / {lag['nfit']}\n")
        f.write("\n[two equations]\n")
        f.write(f"  k1 = {two['k1']:.6g}\n")
        f.write(f"  k2 = {two['k2']:.6g}\n")
        f.write(f"  a  = {two['a']:.6g}\n")
        f.write(f"  Delta X = {two['dX']:.6g}\n")
        f.write(f"  V_pred  = {two['V_pred']:.6g}\n")
        f.write(f"  V_pde slope Xp = {V_pde_p:.6g}\n")
        f.write(f"  V_pde slope Xc = {V_pde_c:.6g}\n")
        f.write(f"  MSE_dXp = {two['mse_p']:.6g}\n")
        f.write(f"  MSE_dXc = {two['mse_c']:.6g}\n")
        f.write(f"  consistency |k1+k2 - b_lag| = {consistency:.6g}\n")
    print(f"wrote {summary_path}")

    if not args.no_animation:
        def interp_series(tq, t_src, y_src):
            return np.interp(tq, t_src, y_src, left=np.nan, right=np.nan)
        t_anim = np.arange(0.0, min(t1, float(times[-1])) + 1e-9, 1.0)
        xp_ode_i = interp_series(t_anim, sol.t, sol.y[0])
        xc_ode_i = interp_series(t_anim, sol.t, sol.y[1])
        x_win = 7.0
        fig, ax = plt.subplots(figsize=(9, 3.8))
        ax.set_xlim(-x_win, x_win); ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.set_xlabel(r"$x - X_P^{\mathrm{PDE}}(t)$  ($L_d$)")
        ax.axhline(0.5, color="k", lw=0.8, alpha=0.2)
        title = ax.set_title("")
        ax.grid(axis="x", alpha=0.3)
        ax.plot([], [], color="C0", lw=3, label=r"$X_P$ PDE")
        ax.plot([], [], color="C1", lw=3, label=r"$X_C$ PDE")
        ax.plot([], [], color="C0", lw=2, ls="--", label=r"$X_P$ ODE")
        ax.plot([], [], color="C1", lw=2, ls="--", label=r"$X_C$ ODE")
        ax.legend(loc="upper center", fontsize=8, ncol=4, bbox_to_anchor=(0.5, 1.18))
        vline_state: list = []

        def frame_fn(frame):
            for ln in vline_state:
                try:
                    ln.remove()
                except Exception:
                    pass
            vline_state.clear()
            t = float(t_anim[frame])
            it = int(np.argmin(np.abs(times - t)))
            ref = xp[it] if np.isfinite(xp[it]) else xp[i0]
            def rel(xx): return xx - ref
            if np.isfinite(xp[it]):
                vline_state.append(ax.axvline(rel(xp[it]), color="C0", lw=3.0))
            if np.isfinite(xc[it]):
                vline_state.append(ax.axvline(rel(xc[it]), color="C1", lw=3.0))
            if frame < len(xp_ode_i) and np.isfinite(xp_ode_i[frame]):
                vline_state.append(ax.axvline(rel(xp_ode_i[frame]), color="C0", lw=2, ls="--"))
            if frame < len(xc_ode_i) and np.isfinite(xc_ode_i[frame]):
                vline_state.append(ax.axvline(rel(xc_ode_i[frame]), color="C1", lw=2, ls="--"))
            title.set_text(
                rf"$t={t:.0f}\,T_0$  |  solid: PDE, dashed: ODE  |  "
                rf"$k_1={k1:.3f}$, $k_2={k2:.3f}$, $\Delta X={dX:.3f}$"
            )
            return vline_state + [title]

        ani = FuncAnimation(fig, frame_fn, frames=len(t_anim), interval=110, blit=False)
        gif_path = os.path.join(outdir, f"centre_ode_vs_pde_animation{suffix}.gif")
        try:
            ani.save(gif_path, writer=PillowWriter(fps=8))
            print(f"wrote {gif_path}")
        except Exception as ex:
            print("animation save failed:", ex)
        plt.close(fig)

    ds.close()


if __name__ == "__main__":
    main()
