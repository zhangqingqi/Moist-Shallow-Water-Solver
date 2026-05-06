"""V21 Fig. 5 reproduction: moisture-flux convergence offset.

V21 Fig. 5 has two panels (both on the same q-shading background):
  (a) moisture-flux vectors `(u q, v q)` with a red cross at max(-div(uq))
  (b) wind vectors `(u, v)`         with a red cross at max(-div(u))
The eastward shift of the red cross between the two panels visualizes the
~1 deformation-radius eastward offset of moisture-flux convergence relative
to velocity convergence.

This script makes Fig. 5 for the moist tracer cases (default and V21-like),
and a "dry equivalent" panel for the dry-Gill run that just shows `h` shading
with the wind vectors and -div(u) peak (since the dry case has no q).
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def diagnostics(ds: xr.Dataset):
    h = ds.h.isel(time=-1).values
    u = ds.u.isel(time=-1).values
    v = ds.v.isel(time=-1).values
    x = ds.x.values
    y = ds.y.values
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    def ddx(f):
        return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * dx)

    def ddy(f):
        out = np.empty_like(f)
        out[1:-1] = (f[2:] - f[:-2]) / (2 * dy)
        out[0] = 0.0
        out[-1] = 0.0
        return out

    ndu = -(ddx(u) + ddy(v))
    if "q" in ds.data_vars:
        q = ds.q.isel(time=-1).values
        nduq = -(ddx(u * q) + ddy(v * q))
    else:
        q = None
        nduq = None
    return h, u, v, q, ndu, nduq, x, y


def _peak_loc(field, x, y, x_window=(10, 30), y_window=(-3, 3)):
    """Argmax of `field` within window."""
    mx = (x >= x_window[0]) & (x <= x_window[1])
    my = (y >= y_window[0]) & (y <= y_window[1])
    sub = field[np.ix_(my.nonzero()[0], mx.nonzero()[0])]
    j, i = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return float(x[mx][i]), float(y[my][j])


def _centroid_loc(field, x, y, x_window=(10, 30), y_window=(-3, 3),
                  thr_frac: float = 0.1):
    """First moment of `field` over points where field > thr_frac * max."""
    mx = (x >= x_window[0]) & (x <= x_window[1])
    my = (y >= y_window[0]) & (y <= y_window[1])
    Xg, Yg = np.meshgrid(x[mx], y[my], indexing="xy")
    sub = field[np.ix_(my.nonzero()[0], mx.nonzero()[0])]
    fmax = float(sub.max())
    if fmax <= 0:
        return float("nan"), float("nan")
    w = np.where(sub > thr_frac * fmax, sub - thr_frac * fmax, 0.0)
    s = float(w.sum())
    if s <= 0:
        return float("nan"), float("nan")
    cx = float((w * Xg).sum() / s)
    cy = float((w * Yg).sum() / s)
    return cx, cy


def panel_moist(ax, ds: xr.Dataset, mode: str, title: str,
                xy_window=(-10, 12, -4.5, 4.5), arrow_skip=(6, 12)):
    """`mode` in {"uq", "u"} selects which arrows to draw."""
    h, u, v, q, ndu, nduq, x, y = diagnostics(ds)
    x0, x1, y0, y1 = xy_window
    win_x = (x - 20.0 >= x0) & (x - 20.0 <= x1)
    win_y = (y >= y0) & (y <= y1)
    ix = win_x.nonzero()[0]
    iy = win_y.nonzero()[0]
    Xg, Yg = np.meshgrid(x[win_x] - 20.0, y[win_y])
    q_w = q[np.ix_(iy, ix)]
    u_w = u[np.ix_(iy, ix)]
    v_w = v[np.ix_(iy, ix)]

    pcm = ax.pcolormesh(Xg, Yg, q_w, cmap="YlGnBu", shading="auto",
                        vmin=float(q_w.min()), vmax=float(q_w.max()))

    # Locate the q maximum on the equator (1D), restricted to a window
    # around the source.  q is essentially saturated to q_s over a wide
    # plateau, so we tie-break by adding a tiny multiple of q_s itself,
    # which puts the marker at the place where the underlying saturation
    # genuinely peaks (= where -h is largest).
    j_eq = int(np.argmin(np.abs(y)))
    alpha = float(ds.attrs.get("alpha", 0.5))
    q0 = float(ds.attrs.get("q0", 1.0))
    qs1d = q0 * np.exp(-alpha * h[j_eq])
    score = q[j_eq] + 1.0e-6 * qs1d
    mwin = (x >= 19) & (x <= 25)
    iwin = mwin.nonzero()[0]
    qx_peak = float(x[iwin][int(np.argmax(score[iwin]))])
    qy_peak = 0.0

    sy, sx = arrow_skip
    Xs = Xg[::sy, ::sx]
    Ys = Yg[::sy, ::sx]
    if mode == "uq":
        Us = (u_w * q_w)[::sy, ::sx]
        Vs = (v_w * q_w)[::sy, ::sx]
        peak_x, peak_y = _peak_loc(nduq, x, y)
        peak_lbl = rf"max $-\nabla\!\cdot\!(uq)$ ($\Delta x = {peak_x - 20.0:+.2f}$)"
        arrow_lbl = r"$\mathbf{u}q$"
    else:
        Us = u_w[::sy, ::sx]
        Vs = v_w[::sy, ::sx]
        peak_x, peak_y = _peak_loc(ndu, x, y)
        peak_lbl = rf"max $-\nabla\!\cdot u$ ($\Delta x = {peak_x - 20.0:+.2f}$)"
        arrow_lbl = r"$\mathbf{u}$"
    speed = np.hypot(Us, Vs)
    smax = float(np.max(speed)) if speed.size else 1.0
    ax.quiver(Xs, Ys, Us, Vs, scale=smax * 12.0, color="black",
              width=0.0035, alpha=0.85)

    ax.plot(0, 0, marker="*", color="orange", ms=14, mec="black", mew=0.8,
            label="heat source")
    ax.plot(qx_peak - 20.0, qy_peak, marker="o", color="lime", ms=12, mew=1.5,
            mec="black",
            label=rf"max $q$ on equator ($\Delta x = {qx_peak - 20.0:+.2f}$)")
    ax.plot(peak_x - 20.0, peak_y, marker="x", color="red", ms=14, mew=2.5,
            label=peak_lbl)
    ax.set_title(rf"{title} - arrows: {arrow_lbl}")
    ax.set_xlabel(r"$x - x_0$  [$L_d$]")
    ax.set_ylabel(r"$y / L_d$")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.legend(fontsize=8, loc="upper right")
    return pcm


def panel_dry(ax, ds: xr.Dataset, title: str,
              xy_window=(-10, 12, -4.5, 4.5), arrow_skip=(6, 12)):
    h, u, v, _q, ndu, _nduq, x, y = diagnostics(ds)
    x0, x1, y0, y1 = xy_window
    win_x = (x - 20.0 >= x0) & (x - 20.0 <= x1)
    win_y = (y >= y0) & (y <= y1)
    ix = win_x.nonzero()[0]
    iy = win_y.nonzero()[0]
    Xg, Yg = np.meshgrid(x[win_x] - 20.0, y[win_y])
    h_w = h[np.ix_(iy, ix)]
    u_w = u[np.ix_(iy, ix)]
    v_w = v[np.ix_(iy, ix)]

    vmax = float(np.max(np.abs(h_w)))
    pcm = ax.pcolormesh(Xg, Yg, h_w, cmap="RdBu_r", shading="auto",
                        vmin=-vmax, vmax=vmax)
    sy, sx = arrow_skip
    Xs = Xg[::sy, ::sx]
    Ys = Yg[::sy, ::sx]
    Us = u_w[::sy, ::sx]
    Vs = v_w[::sy, ::sx]
    speed = np.hypot(Us, Vs)
    smax = float(np.max(speed)) if speed.size else 1.0
    ax.quiver(Xs, Ys, Us, Vs, scale=smax * 12.0, color="black", width=0.0035,
              alpha=0.85)

    peak_x, peak_y = _peak_loc(ndu, x, y)
    # h-min on the equator (1D) so the depression centre is unambiguous,
    # tie-broken by adding a tiny -h-bias.
    j_eq = int(np.argmin(np.abs(y)))
    mwin = (x >= 18) & (x <= 24)
    iwin = mwin.nonzero()[0]
    h_min_x = float(x[iwin][int(np.argmin(h[j_eq][iwin]))])
    ax.plot(0, 0, marker="*", color="orange", ms=14, mec="black", mew=0.8,
            label="heat source")
    ax.plot(peak_x - 20.0, peak_y, marker="x", color="red", ms=14, mew=2.5,
            label=rf"max $-\nabla\!\cdot u$ ($\Delta x = {peak_x - 20.0:+.2f}$)")
    ax.plot(h_min_x - 20.0, 0, marker="o", color="cyan", ms=12, mew=1.5,
            mec="black",
            label=rf"min $h$ on equator ($\Delta x = {h_min_x - 20.0:+.2f}$)")
    ax.set_title(rf"{title} - arrows: $\mathbf{{u}}$")
    ax.set_xlabel(r"$x - x_0$  [$L_d$]")
    ax.set_ylabel(r"$y / L_d$")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.legend(fontsize=8, loc="upper right")
    return pcm


def main():
    out_dir = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe/output"
    fig_dir = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe/figures"

    # 3 rows x 2 cols.  Row 1: dry (single panel duplicated for symmetry).
    # Rows 2-3: moist (default and V21-like), with uq arrows on the left and
    # u arrows on the right -- exactly V21 Fig. 5.
    fig = plt.figure(figsize=(15, 14))
    gs = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.25)

    # Row 1: dry-Gill, single combined panel spanning two columns
    ax_dry = fig.add_subplot(gs[0, :])
    p_dry = os.path.join(out_dir, "exp1_dry_gill.nc")
    if os.path.exists(p_dry):
        with xr.open_dataset(p_dry) as ds:
            pcm_dry = panel_dry(ax_dry, ds,
                                "Dry Gill (exp1, r=0.1, σ=0.5)")
            fig.colorbar(pcm_dry, ax=ax_dry, fraction=0.025, pad=0.02, label=r"$h$")

    # Row 2: moist tracer default
    p_def = os.path.join(out_dir, "exp2_moist_tracer.nc")
    if os.path.exists(p_def):
        ax_a = fig.add_subplot(gs[1, 0])
        ax_b = fig.add_subplot(gs[1, 1])
        with xr.open_dataset(p_def) as ds:
            pa = panel_moist(ax_a, ds, "uq", "Moist default (r=0.1, σ=0.5)")
            pb = panel_moist(ax_b, ds, "u",  "Moist default (r=0.1, σ=0.5)")
        fig.colorbar(pa, ax=ax_a, fraction=0.04, pad=0.02, label=r"$q$")
        fig.colorbar(pb, ax=ax_b, fraction=0.04, pad=0.02, label=r"$q$")

    # Row 3: V21-like + finite tau_c so -div(uq) genuinely shifts east of -div(u)
    p_v21 = os.path.join(out_dir, "exp2_w2sig2_tc2.nc")
    if os.path.exists(p_v21):
        ax_a = fig.add_subplot(gs[2, 0])
        ax_b = fig.add_subplot(gs[2, 1])
        with xr.open_dataset(p_v21) as ds:
            pa = panel_moist(ax_a, ds, "uq", "Moist V21-like (r=0.05, σ=2.0, τ_c=2.0)")
            pb = panel_moist(ax_b, ds, "u",  "Moist V21-like (r=0.05, σ=2.0, τ_c=2.0)")
        fig.colorbar(pa, ax=ax_a, fraction=0.04, pad=0.02, label=r"$q$")
        fig.colorbar(pb, ax=ax_b, fraction=0.04, pad=0.02, label=r"$q$")

    fig.suptitle(
        "V21 Fig. 5-style.  Shading: $h$ (dry top) or $q$ (moist).  "
        "Arrows: moisture flux $\\mathbf{u}q$ (left moist column) or wind $\\mathbf{u}$ (right column).  "
        "Markers: heat source ($\\bigstar$), max convergence ($\\times$, follows the field of the panel), "
        "min $h$ or max $q$ on equator ($\\bullet$).",
        y=0.998, fontsize=10,
    )
    out_path = os.path.join(fig_dir, "v21_fig5_dry_and_moist.png")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
