#!/usr/bin/env python3
"""Equatorial max(-div u) vs time and comparison to U_x * (L/pi) with L = 1.

Uses the same `divergence` operator as the dynamics (periodic x, v=0 walls).

For the convection-centre velocity, use either the stored condensation-centre
track ``center_C_x`` or the depression-centre track ``center_h_x`` (this is
the x-centroid of a thresholded **-h** anomaly in ``run_case``, not min(h)).

Example:
    python scripts/plot_max_neg_div_equator.py output/exp3_long_R5_maxsmooth.nc
    python scripts/plot_max_neg_div_equator.py output/exp3_long_R5_maxsmooth.nc --xc negh
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from betaplane_swe.grid import divergence


def unwrap_centroid(cx: np.ndarray, Lx: float) -> np.ndarray:
    cx = np.asarray(cx, dtype=float).copy()
    if np.any(~np.isfinite(cx)):
        idx = np.where(np.isfinite(cx))[0][0]
        cx[:idx] = cx[idx]
    diffs = np.diff(cx)
    diffs = np.mod(diffs + 0.5 * Lx, Lx) - 0.5 * Lx
    return np.concatenate([[cx[0]], cx[0] + np.cumsum(diffs)])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("nc", help="Path to NetCDF output")
    p.add_argument(
        "--xc",
        choices=("C", "negh"),
        default="C",
        help="Track for X_c: C=condensation centre; negh=centre of -h depression",
    )
    p.add_argument(
        "--outdir",
        default=None,
        help="Figure directory (default: figures/<run_basename>/)",
    )
    args = p.parse_args()

    nc_path = os.path.abspath(args.nc)
    run = os.path.splitext(os.path.basename(nc_path))[0]
    outdir = args.outdir or os.path.join(_ROOT, "figures", run)
    os.makedirs(outdir, exist_ok=True)

    ds = xr.open_dataset(nc_path)
    t = ds["time"].values.astype(float)
    y = ds["y"].values.astype(float)
    u = ds["u"].values
    v = ds["v"].values
    Lx = float(ds.attrs["Lx"])
    dx = float(ds.attrs["dx"])
    dy = float(ds.attrs["dy"])
    T_spinup = float(ds.attrs.get("T_spinup", 30.0))

    if args.xc == "C":
        cx_raw = ds["center_C_x"].values.astype(float)
        xc_label = r"$\dot X_c$ (centre of $C$)"
        ratio_ylabel = r"$\dot X_c\,(C) / (U_x L/\pi)$"
    else:
        cx_raw = ds["center_h_x"].values.astype(float)
        xc_label = r"$\dot X_c$ (centre of $-h$)"
        ratio_ylabel = r"$\dot X_c\,(-h) / (U_x L/\pi)$"

    j_eq = int(np.argmin(np.abs(y)))
    nt = u.shape[0]
    Ux = np.empty(nt)
    for k in range(nt):
        div = divergence(u[k], v[k], dx, dy)
        Ux[k] = float(np.max(-div[j_eq, :]))

    L_nd = 1.0
    delta_x = L_nd / np.pi
    pred = Ux * delta_x

    cx_u = unwrap_centroid(cx_raw, Lx)
    xcdot = np.gradient(cx_u, t, edge_order=2)

    post = t >= T_spinup

    fig1, ax = plt.subplots(figsize=(9, 3.5), constrained_layout=True)
    ax.plot(t, Ux, color="C0", lw=1.0)
    ax.axvline(T_spinup, color="k", ls=":", lw=0.8, alpha=0.6, label=f"T_spinup={T_spinup:g}")
    ax.set_xlabel("time")
    ax.set_ylabel(r"$U_x = \max_x(-\nabla\!\cdot\mathbf{u})$ on equator")
    ax.set_title(f"{run} — equator y={y[j_eq]:.4g}")
    ax.legend(loc="upper right", fontsize=8)
    p1 = os.path.join(outdir, "max_neg_div_equator_vs_time.png")
    fig1.savefig(p1, dpi=150)
    plt.close(fig1)

    fig2, axes = plt.subplots(3, 1, figsize=(9, 8.5), sharex=True, constrained_layout=True)
    axes[0].plot(t, Ux, color="C0", lw=1.0)
    axes[0].set_ylabel(r"$U_x$")
    axes[0].axvline(T_spinup, color="k", ls=":", lw=0.8, alpha=0.6)
    axes[0].set_title(rf"Compare {xc_label} to $U_x L/\pi$ with $L=1$ (non-dimensional)")

    axes[1].plot(t, xcdot, color="C1", lw=1.0, label=xc_label)
    axes[1].plot(t, pred, color="C2", lw=1.0, alpha=0.85, label=r"$U_x\,L/\pi$, $L=1$")
    axes[1].set_ylabel("velocity")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].axvline(T_spinup, color="k", ls=":", lw=0.8, alpha=0.6)

    ratio = np.divide(xcdot, pred, out=np.full_like(xcdot, np.nan), where=np.abs(pred) > 1e-12)
    axes[2].plot(t, ratio, color="C4", lw=0.9)
    axes[2].axhline(1.0, color="k", ls="--", lw=0.8, alpha=0.5)
    axes[2].set_ylabel(ratio_ylabel)
    axes[2].set_xlabel("time")
    rmed = float(np.median(np.abs(ratio[post])))
    axes[2].set_ylim(0.0, max(0.15, min(3.0, 1.5 * rmed)) if np.isfinite(rmed) else None)

    if args.xc == "C":
        p2 = os.path.join(outdir, "max_neg_div_equator_vs_Xcdot.png")
    else:
        p2 = os.path.join(outdir, "max_neg_div_equator_vs_Xcdot_negh.png")
    fig2.savefig(p2, dpi=150)
    plt.close(fig2)

    m_pred = float(np.mean(pred[post]))
    m_xc = float(np.mean(xcdot[post]))
    corr = float(np.corrcoef(xcdot[post], pred[post])[0, 1])
    print(f"Wrote {p1}\nWrote {p2}")
    print(f"L={L_nd} (non-dimensional), L/pi={delta_x:.6g}")
    print(
        f"post-spinup means: Ux={np.mean(Ux[post]):.4g}, "
        f"Ux*L/pi={m_pred:.4g}, Xcdot={m_xc:.4g}, mean ratio={m_xc/m_pred:.4g}"
    )
    print(f"corr(Xcdot, Ux*L/pi) for t>={T_spinup:g}: {corr:.4g}")

    ds.close()


if __name__ == "__main__":
    main()
