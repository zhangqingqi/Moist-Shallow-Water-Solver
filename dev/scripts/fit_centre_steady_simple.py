#!/usr/bin/env python3
"""Minimal steady-state fit for the Vallis two-centre ODE.

Only this case is used:
    X_P = centroid of max(-div(u), 0)
    X_C = centroid of C

Fit the steady translating solution
    X_P(t) = X0 + c t
    X_C(t) = X0 + c t + delta

Then translate the two measured numbers into the ODE notation
    dX_P/dt = k1 (X_C - X_P)
    dX_C/dt = k2 ([X_P + DeltaX] - X_C)

At steady state:
    c = k1 delta
    c = k2 DeltaX - k2 delta

So the data directly give k1 = c / delta.  The product k2 DeltaX is not
separately identifiable from c and delta unless k2 is specified.  In the
Vallis MJO limit k2 << k1, k2 DeltaX is approximately c.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass

_MPLCONFIGDIR = os.path.join("/tmp", f"matplotlib-{os.getuid()}")
os.makedirs(_MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPLCONFIGDIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from betaplane_swe.grid import divergence  # noqa: E402


@dataclass
class SteadyFit:
    t: np.ndarray
    xp: np.ndarray
    xc: np.ndarray
    X0: float
    c: float
    delta: float
    k1: float
    r2: float
    rms_p: float
    rms_c: float
    delta_std: float
    n: int


def periodic_centroid_x(x: np.ndarray, weights_x: np.ndarray, Lx: float) -> float:
    """Centroid on periodic x using the first circular moment."""
    w = np.maximum(np.asarray(weights_x, dtype=float), 0.0)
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


def unwrap_periodic(track: np.ndarray, Lx: float) -> np.ndarray:
    out = np.asarray(track, dtype=float).copy()
    for i in range(1, out.size):
        if not np.isfinite(out[i]) or not np.isfinite(out[i - 1]):
            continue
        step = out[i] - out[i - 1]
        step = (step + 0.5 * Lx) % Lx - 0.5 * Lx
        out[i] = out[i - 1] + step
    return out


def compute_centres(ds: xr.Dataset, sigma_y: float) -> tuple[np.ndarray, np.ndarray]:
    Lx = float(ds.attrs["Lx"])
    dx = float(ds.attrs["dx"])
    dy = float(ds.attrs["dy"])
    x = ds["x"].values.astype(float)
    y = ds["y"].values.astype(float)

    wy = np.exp(-0.5 * (y / max(sigma_y, 1e-12)) ** 2)
    wy /= float(np.sum(wy))

    nt = ds.sizes["time"]
    xp = np.full(nt, np.nan)
    xc = np.full(nt, np.nan)
    for i in range(nt):
        u = ds["u"].isel(time=i).values
        v = ds["v"].isel(time=i).values
        C = ds["C"].isel(time=i).values

        conv = np.maximum(-divergence(u, v, dx, dy), 0.0)
        xp_profile = np.sum(conv * wy[:, None], axis=0)
        xc_profile = np.sum(C * wy[:, None], axis=0)

        xp[i] = periodic_centroid_x(x, xp_profile, Lx)
        xc[i] = periodic_centroid_x(x, xc_profile, Lx)

    return unwrap_periodic(xp, Lx), unwrap_periodic(xc, Lx)


def fit_steady(times: np.ndarray, xp: np.ndarray, xc: np.ndarray, tlo: float, thi: float) -> SteadyFit:
    mask = (times > tlo) & (times < thi) & np.isfinite(xp) & np.isfinite(xc)
    t = times[mask]
    xpw = xp[mask]
    xcw = xc[mask]
    n = int(t.size)
    if n < 3:
        raise ValueError("fit window has fewer than 3 valid samples")

    # One least-squares model:
    #   xp = X0 + c t
    #   xc = X0 + c t + delta
    A = np.zeros((2 * n, 3), dtype=float)
    A[:n, 0] = 1.0
    A[:n, 1] = t
    A[n:, 0] = 1.0
    A[n:, 1] = t
    A[n:, 2] = 1.0
    rhs = np.concatenate([xpw, xcw])

    X0, c, delta = np.linalg.lstsq(A, rhs, rcond=None)[0]
    pred_p = X0 + c * t
    pred_c = X0 + c * t + delta
    res_p = xpw - pred_p
    res_c = xcw - pred_c

    ss_res = float(np.sum(res_p ** 2) + np.sum(res_c ** 2))
    ss_tot = float(np.sum((rhs - np.mean(rhs)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")

    k1 = c / delta if abs(delta) > 1e-12 else float("nan")
    return SteadyFit(
        t=t,
        xp=xpw,
        xc=xcw,
        X0=float(X0),
        c=float(c),
        delta=float(delta),
        k1=float(k1),
        r2=r2,
        rms_p=float(np.sqrt(np.mean(res_p ** 2))),
        rms_c=float(np.sqrt(np.mean(res_c ** 2))),
        delta_std=float(np.std(xcw - xpw, ddof=1)),
        n=n,
    )


def write_summary(path: str, nc_path: str, sigma_y: float, tlo: float, thi: float, fit: SteadyFit) -> None:
    lines = [
        "minimal steady Vallis fit",
        f"file: {nc_path}",
        "centres: X_P=div, X_C=C",
        f"sigma_y: {sigma_y:g}",
        f"window: {tlo:g} < t < {thi:g} (n={fit.n})",
        "",
        "[direct steady solution]",
        "X_P = X0 + c t",
        "X_C = X0 + c t + delta",
        f"X0 = {fit.X0:.8g}",
        f"c = V = {fit.c:.8g}",
        f"delta = X_C - X_P = {fit.delta:.8g} (std {fit.delta_std:.8g})",
        f"R2_steady = {fit.r2:.8g}",
        f"rms_P = {fit.rms_p:.8g}",
        f"rms_C = {fit.rms_c:.8g}",
        "",
        "[ODE language]",
        "dX_P/dt = k1 (X_C - X_P)",
        "dX_C/dt = k2 ([X_P + DeltaX] - X_C)",
        f"k1 = c / delta = {fit.k1:.8g}",
        "k2_DeltaX = c + k2 * delta  (requires k2)",
        f"MJO-limit estimate, k2 << k1: k2_DeltaX ~= c = {fit.c:.8g}",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def plot_fit(path: str, times: np.ndarray, xp: np.ndarray, xc: np.ndarray, tlo: float, thi: float, fit: SteadyFit) -> None:
    fig, axes = plt.subplots(
        2,
        1,
        figsize=(9.0, 6.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0]},
        constrained_layout=True,
    )

    ax = axes[0]
    good = np.isfinite(xp) & np.isfinite(xc)
    ax.plot(times[good], xp[good], color="C0", lw=1.4, label=r"$X_P$: div")
    ax.plot(times[good], xc[good], color="C1", lw=1.4, label=r"$X_C$: C")
    ax.plot(fit.t, fit.X0 + fit.c * fit.t, "--", color="C0", lw=1.6, label=r"$X_0 + c t$")
    ax.plot(
        fit.t,
        fit.X0 + fit.c * fit.t + fit.delta,
        "--",
        color="C1",
        lw=1.6,
        label=r"$X_0 + c t + \delta$",
    )
    ax.axvspan(tlo, thi, color="0.5", alpha=0.12)
    ax.set_ylabel(r"x position ($L_d$, unwrapped)")
    ax.set_title(
        rf"$c={fit.c:.4f}$, $\delta={fit.delta:+.4f}$, "
        rf"$k_1=c/\delta={fit.k1:+.4f}$, $R^2={fit.r2:.4f}$"
    )
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    delta_t = xc - xp
    ax.plot(times[good], delta_t[good], color="C4", lw=1.1, label=r"$X_C-X_P$")
    ax.axhline(fit.delta, color="k", ls="--", lw=1.0, label=rf"$\delta={fit.delta:+.4f}$")
    ax.axhline(0.0, color="0.3", lw=0.6)
    ax.axvspan(tlo, thi, color="0.5", alpha=0.12)
    ax.set_xlabel(r"time ($T_0$)")
    ax.set_ylabel(r"$X_C-X_P$")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)

    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nc",
        default=os.path.join(ROOT, "output", "exp3_long_R5_maxsmooth.nc"),
        help="NetCDF file to read.",
    )
    parser.add_argument("--sigma-y", type=float, default=0.3)
    parser.add_argument("--tlo", type=float, default=30.0)
    parser.add_argument("--thi", type=float, default=100.0)
    parser.add_argument("--outdir", default=None)
    args = parser.parse_args()

    nc_path = os.path.abspath(args.nc)
    run_name = os.path.splitext(os.path.basename(nc_path))[0]
    outdir = args.outdir or os.path.join(ROOT, "figures", run_name)
    os.makedirs(outdir, exist_ok=True)

    with xr.open_dataset(nc_path) as ds:
        times = ds["time"].values.astype(float)
        xp, xc = compute_centres(ds, args.sigma_y)

    fit = fit_steady(times, xp, xc, args.tlo, args.thi)

    fig_path = os.path.join(outdir, "centre_steady_simple_div_C.png")
    txt_path = os.path.join(outdir, "centre_steady_simple_div_C.txt")
    plot_fit(fig_path, times, xp, xc, args.tlo, args.thi, fit)
    write_summary(txt_path, nc_path, args.sigma_y, args.tlo, args.thi, fit)

    print("minimal steady Vallis fit")
    print(f"file: {nc_path}")
    print(f"window: {args.tlo:g} < t < {args.thi:g} (n={fit.n})")
    print(f"X_P = X0 + c t,  X_C = X0 + c t + delta")
    print(f"X0 = {fit.X0:.6f}")
    print(f"c = V = {fit.c:.6f}")
    print(f"delta = X_C - X_P = {fit.delta:+.6f} (std {fit.delta_std:.6f})")
    print(f"k1 = c / delta = {fit.k1:+.6f}")
    print(f"R2_steady = {fit.r2:.6f}")
    print(f"rms_P = {fit.rms_p:.6f}")
    print(f"rms_C = {fit.rms_c:.6f}")
    print("k2_DeltaX = c + k2 * delta  (k2 needed for exact value)")
    print(f"MJO-limit k2_DeltaX ~= c = {fit.c:.6f}")
    print(f"wrote {fig_path}")
    print(f"wrote {txt_path}")


if __name__ == "__main__":
    main()
