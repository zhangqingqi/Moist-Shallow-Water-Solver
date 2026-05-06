#!/usr/bin/env python3
"""Meridional symmetry diagnostics: D_phi(t,x,y) = phi(t,x,y) - phi(t,x,-y).

Uses the stored y coordinate: for each row j, the opposite latitude is
y[Ny-1-j], so D = phi[:, j, :] - phi[:, Ny-1-j, :].

Writes figures under ``figures/<exp_name>/debug/`` by default.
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


def antisym_along_y(field: np.ndarray) -> np.ndarray:
    """field shape (time, Ny, Nx); return same shape with D[j] = f[j]-f[-1-j]."""
    return field - field[:, ::-1, :]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--nc",
        default=os.path.join(_ROOT, "output", "exp3_long_tc1.nc"),
        help="NetCDF from NCLogger (time, y, x).",
    )
    p.add_argument(
        "--outdir",
        default=None,
        help="Output directory (default: figures/<stem>/debug next to nc).",
    )
    args = p.parse_args()

    nc_path = os.path.abspath(args.nc)
    if not os.path.isfile(nc_path):
        raise SystemExit(f"missing NetCDF: {nc_path}")

    stem = os.path.splitext(os.path.basename(nc_path))[0]
    outdir = (
        args.outdir
        if args.outdir
        else os.path.join(_ROOT, "figures", stem, "debug")
    )
    os.makedirs(outdir, exist_ok=True)

    ds = xr.open_dataset(nc_path)
    y = np.asarray(ds["y"].values, dtype=float)
    x = np.asarray(ds["x"].values, dtype=float)
    t = np.asarray(ds["time"].values, dtype=float)
    Ny = y.size

    pair_err = np.max(np.abs(y + y[::-1]))
    with open(os.path.join(outdir, "y_flip_metadata.txt"), "w", encoding="utf-8") as f:
        f.write(f"nc_path: {nc_path}\n")
        f.write(f"Ny={Ny}, max_j |y[j] + y[Ny-1-j]| = {pair_err:.6e}\n")
        f.write(f"allclose y + y[::-1] == 0: {np.allclose(y + y[::-1], 0.0)}\n")

    h = np.asarray(ds["h"].values, dtype=float)
    q = np.asarray(ds["q"].values, dtype=float)

    d_h = antisym_along_y(h)
    d_q = antisym_along_y(q)

    # Scalar time series (whole domain).
    max_abs_h = np.max(np.abs(d_h), axis=(1, 2))
    rms_h = np.sqrt(np.mean(d_h**2, axis=(1, 2)))
    max_abs_q = np.max(np.abs(d_q), axis=(1, 2))
    rms_q = np.sqrt(np.mean(d_q**2, axis=(1, 2)))

    max_abs_q_raw = np.max(np.abs(q), axis=(1, 2))
    q_blow_thresh = 1.0e6
    over_q = np.where(max_abs_q_raw > q_blow_thresh)[0]
    t_q_blow = float(t[over_q[0]]) if over_q.size else float("nan")

    # Hovmoller: max over y of |D| at each (t, x).
    hov_h = np.max(np.abs(d_h), axis=1)
    hov_q = np.max(np.abs(d_q), axis=1)

    # --- plots ---
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(t, max_abs_h, label=r"$\max|h(x,y)-h(x,-y)|$")
    axes[0].plot(t, rms_h, label=r"$\mathrm{RMS}(h(x,y)-h(x,-y))$")
    axes[0].set_ylabel("h asymmetry")
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(f"{stem}: meridional antisymmetric part of h")

    axes[1].plot(t, max_abs_q, label=r"$\max|q(x,y)-q(x,-y)|$")
    axes[1].plot(t, rms_q, label=r"$\mathrm{RMS}(q(x,y)-q(x,-y))$")
    axes[1].set_xlabel(r"time $t$")
    axes[1].set_ylabel("q asymmetry")
    axes[1].set_yscale("symlog", linthresh=1e-6)
    axes[1].legend(loc="upper right", fontsize=9)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_title(
        f"{stem}: meridional antisymmetric part of q (symlog; "
        f"first max|q|>{q_blow_thresh:.0g} at t≈{t_q_blow:.2f})"
    )

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "symmetry_max_rms_timeseries.png"), dpi=150)
    plt.close(fig)

    # q-only linear scale before moisture field blows up (numerical).
    if np.isfinite(t_q_blow):
        mask = t < t_q_blow
        if mask.sum() > 2:
            fig, ax = plt.subplots(figsize=(9, 3.5))
            ax.plot(t[mask], max_abs_q[mask], label=r"$\max|\Delta q|$")
            ax.plot(t[mask], rms_q[mask], label=r"$\mathrm{RMS}(\Delta q)$")
            ax.set_xlabel(r"time $t$")
            ax.set_ylabel(r"$q$ asymmetry (linear)")
            ax.set_title(
                f"{stem}: Δq while max|q| < {q_blow_thresh:.0g} "
                f"(before numerical blow-up near t≈{t_q_blow:.1f})"
            )
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(
                os.path.join(outdir, "symmetry_q_timeseries_pre_blowup_linear.png"),
                dpi=150,
            )
            plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    im0 = axes[0].pcolormesh(
        x, t, hov_h, shading="auto", cmap="magma", rasterized=True
    )
    axes[0].set_ylabel(r"time $t$")
    axes[0].set_title(r"$\max_y |h(x,y)-h(x,-y)|$")
    fig.colorbar(im0, ax=axes[0], label="max |Δh|")

    vmax_q_vis = float(np.nanpercentile(hov_q[np.isfinite(hov_q)], 99.5))
    vmax_q_vis = max(vmax_q_vis, 1e-12)
    im1 = axes[1].pcolormesh(
        x,
        t,
        np.clip(hov_q, 0.0, vmax_q_vis),
        shading="auto",
        cmap="magma",
        rasterized=True,
        vmin=0.0,
        vmax=vmax_q_vis,
    )
    axes[1].set_xlabel(r"$x$")
    axes[1].set_ylabel(r"time $t$")
    axes[1].set_title(
        rf"$\max_y |q(x,y)-q(x,-y)|$ (clip display at {vmax_q_vis:.3g})"
    )
    fig.colorbar(im1, ax=axes[1], label="max |Δq| (clipped)")

    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "symmetry_hovmoller_maxabs_x_t.png"), dpi=150)
    plt.close(fig)

    # Snapshots: early / mid integration before q overflow dominates visuals.
    t_candidates = [0.0, 30.0, 60.0, 90.0, float(t[-1])]
    t_snap = []
    seen_idx: set[int] = set()
    for tc in t_candidates:
        if tc <= t[-1] + 1e-6:
            idx = int(np.argmin(np.abs(t - tc)))
            if idx not in seen_idx:
                seen_idx.add(idx)
                t_snap.append(float(t[idx]))
    t_indices = [int(np.argmin(np.abs(t - ts))) for ts in t_snap]

    X, Y = np.meshgrid(x, y)
    i_ref_q = int(np.argmin(np.abs(t - min(60.0, float(t[-1])))))
    vmax_q_ref = float(np.percentile(np.abs(d_q[i_ref_q]), 99.5))
    vmax_q_ref = max(vmax_q_ref, 1e-12)

    for ti, ts in zip(t_indices, t_snap):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        vmax_h = float(np.percentile(np.abs(d_h[ti]), 99))
        vmax_h = max(vmax_h, 1e-12)
        vmax_q = float(np.percentile(np.abs(d_q[ti]), 99.5))
        if not np.isfinite(vmax_q) or vmax_q > 100.0 * vmax_q_ref:
            vmax_q = vmax_q_ref
            q_plot = np.clip(d_q[ti], -vmax_q, vmax_q)
            q_note = " (q clipped for display)"
        else:
            q_plot = d_q[ti]
            q_note = ""
        vmax_q = max(vmax_q, 1e-12)

        pcm0 = axes[0].pcolormesh(
            X,
            Y,
            d_h[ti],
            shading="auto",
            cmap="RdBu_r",
            vmin=-vmax_h,
            vmax=vmax_h,
            rasterized=True,
        )
        axes[0].set_aspect("auto")
        axes[0].set_xlabel(r"$x$")
        axes[0].set_ylabel(r"$y$")
        axes[0].set_title(rf"$h(x,y)-h(x,-y)$ at $t={ts:.1f}$")
        fig.colorbar(pcm0, ax=axes[0], shrink=0.75)

        pcm1 = axes[1].pcolormesh(
            X,
            Y,
            q_plot,
            shading="auto",
            cmap="RdBu_r",
            vmin=-vmax_q,
            vmax=vmax_q,
            rasterized=True,
        )
        axes[1].set_aspect("auto")
        axes[1].set_xlabel(r"$x$")
        axes[1].set_ylabel(r"$y$")
        axes[1].set_title(rf"$q(x,y)-q(x,-y)$ at $t={ts:.1f}$" + q_note)
        fig.colorbar(pcm1, ax=axes[1], shrink=0.75)

        fig.suptitle(f"{stem} antisymmetric snapshot", fontsize=11)
        fig.tight_layout()
        out_png = os.path.join(outdir, f"snapshot_dh_dq_t{ts:06.1f}.png")
        fig.savefig(out_png, dpi=140)
        plt.close(fig)

    # Optional: mark spin-up if present
    t_spin = ds.attrs.get("T_spinup", None)
    summary_lines = [
        f"experiment file: {nc_path}",
        f"max |y[j]+y[-1-j]| on stored grid: {pair_err:.6e}",
        "",
        "D_phi = phi(x,y) - phi(x,-y) using y row flip (equivalent to -y on this grid).",
        "",
        f"Moisture field: first time with max|q| > {q_blow_thresh:.0g} is t ≈ {t_q_blow:.6f}.",
        "After that, |q| grows without bound (numerical instability); Δq metrics are dominated",
        "by that blow-up, not meridional symmetry alone. See pre-blow-up q plot.",
        "",
        "global extrema over time (raw):",
        f"  max_t max|Δh|: {float(np.max(max_abs_h)):.6e}",
        f"  max_t RMS(Δh): {float(np.max(rms_h)):.6e}",
        f"  max_t max|Δq|: {float(np.max(max_abs_q)):.6e}",
        f"  max_t RMS(Δq): {float(np.max(rms_q)):.6e}",
        "",
        f"at t=0: max|Δh|={max_abs_h[0]:.6e}, RMS(Δh)={rms_h[0]:.6e}",
        f"at t=0: max|Δq|={max_abs_q[0]:.6e}, RMS(Δq)={rms_q[0]:.6e}",
    ]
    if t_spin is not None:
        summary_lines.append(f"T_spinup (attrs): {t_spin}")

    summary_path = os.path.join(outdir, "symmetry_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print("\n".join(summary_lines))
    print(f"\nWrote diagnostics to: {outdir}/")


if __name__ == "__main__":
    main()
