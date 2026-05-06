#!/usr/bin/env python3
"""Side-by-side comparison of exp3_long_R1_lockyc vs exp3_long_R5_maxsmooth.

Produces:
    figures/exp3_long_compare/asym_h_timeseries.png
    figures/exp3_long_compare/center_tracks.png
    figures/exp3_long_compare/hovmoller_h_eq.png
    figures/exp3_long_compare/maxabs_h_q_KE.png
    figures/exp3_long_compare/summary.txt
"""
from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ROOT = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe"
OUTDIR = os.path.join(ROOT, "figures", "exp3_long_compare")
os.makedirs(OUTDIR, exist_ok=True)

RUNS = {
    "R1 lock_yc": os.path.join(ROOT, "output", "exp3_long_R1_lockyc.nc"),
    "R5 max_smooth": os.path.join(ROOT, "output", "exp3_long_R5_maxsmooth.nc"),
}


def load(p):
    ds = xr.open_dataset(p)
    t = ds["time"].values
    x = ds["x"].values
    y = ds["y"].values
    h = ds["h"].values
    q = ds["q"].values
    KE = ds["KE"].values if "KE" in ds else None
    cx_h = ds["center_h_x"].values if "center_h_x" in ds else None
    cx_C = ds["center_C_x"].values if "center_C_x" in ds else None
    cx_Q = ds["center_Q_x"].values if "center_Q_x" in ds else None
    ds.close()
    asym_h = np.max(np.abs(0.5 * (h - h[:, ::-1, :])), axis=(1, 2))
    asym_q = np.max(np.abs(0.5 * (q - q[:, ::-1, :])), axis=(1, 2))
    j_eq = int(np.argmin(np.abs(y)))
    h_eq = h[:, j_eq, :]
    return dict(
        t=t, x=x, y=y, h=h, q=q, KE=KE,
        cx_h=cx_h, cx_C=cx_C, cx_Q=cx_Q,
        asym_h=asym_h, asym_q=asym_q, h_eq=h_eq,
    )


def main():
    data = {label: load(p) for label, p in RUNS.items()}

    # 1) symmetry timeseries
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for label, d in data.items():
        axes[0].plot(d["t"], d["asym_h"], label=label)
        axes[1].plot(d["t"], d["asym_q"], label=label)
    axes[0].set_yscale("symlog", linthresh=1e-12)
    axes[1].set_yscale("symlog", linthresh=1e-12)
    axes[0].set_ylabel(r"max$_{x,y}|h(x,y)-h(x,-y)|$")
    axes[1].set_ylabel(r"max$_{x,y}|q(x,y)-q(x,-y)|$")
    axes[1].set_xlabel(r"time $t$")
    axes[0].set_title("exp3_long: meridional antisymmetric component")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "asym_h_timeseries.png"), dpi=140)
    plt.close(fig)

    # 2) center tracks
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for label, d in data.items():
        if d["cx_h"] is not None:
            ax.plot(d["t"], d["cx_h"], label=f"{label}: center(-h)")
        if d["cx_Q"] is not None:
            ax.plot(d["t"], d["cx_Q"], "--", alpha=0.7, label=f"{label}: heater")
    ax.set_xlabel("t")
    ax.set_ylabel("x-centroid")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_title("exp3_long: zonal centre tracks")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "center_tracks.png"), dpi=140)
    plt.close(fig)

    # 3) hovmoller h(x, y=0, t) for each run
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (label, d) in zip(axes, data.items()):
        vmax = float(np.percentile(np.abs(d["h_eq"]), 99))
        vmax = max(vmax, 1e-6)
        pcm = ax.pcolormesh(
            d["x"], d["t"], d["h_eq"],
            cmap="RdBu_r", vmin=-vmax, vmax=vmax,
            shading="auto", rasterized=True,
        )
        ax.set_title(f"{label}: h(x, y=0, t)")
        ax.set_xlabel("x")
        fig.colorbar(pcm, ax=ax, shrink=0.85)
    axes[0].set_ylabel("t")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "hovmoller_h_eq.png"), dpi=140)
    plt.close(fig)

    # 4) max|h|, KE, max(q)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for label, d in data.items():
        max_abs_h = np.max(np.abs(d["h"]), axis=(1, 2))
        max_q = np.max(d["q"], axis=(1, 2))
        axes[0].plot(d["t"], max_abs_h, label=label)
        if d["KE"] is not None:
            axes[1].plot(d["t"], d["KE"], label=label)
        axes[2].plot(d["t"], max_q, label=label)
    axes[0].set_ylabel("max|h|")
    axes[1].set_ylabel("KE")
    axes[2].set_ylabel("max(q)")
    axes[2].set_xlabel("t")
    for ax in axes:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "maxabs_h_q_KE.png"), dpi=140)
    plt.close(fig)

    # propagation speed in stable window
    lines = ["exp3_long fix comparison", "=" * 40, ""]
    for label, d in data.items():
        cx = d["cx_h"]
        t = d["t"]
        if cx is not None:
            mask = (t >= 40) & (t <= 80) & np.isfinite(cx)
            if mask.sum() > 4:
                slope = np.polyfit(t[mask], cx[mask], 1)[0]
                lines.append(f"{label}: dx/dt over t in [40,80] = {slope:+.4f} c")
        lines.append(
            f"  max(asym_h) = {d['asym_h'].max():.3e}, "
            f"max|h| = {np.abs(d['h']).max():.3e}, "
            f"max(q) = {d['q'].max():.3e}, min(q) = {d['q'].min():.3e}"
        )
        lines.append("")
    print("\n".join(lines))
    with open(os.path.join(OUTDIR, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote comparison figures to {OUTDIR}/")


if __name__ == "__main__":
    main()
