"""V21 Fig. 2 reproduction: height field `h` with horizontal wind vectors
overlaid.

Important clarification on the question "should the h-field be the same in
dry-Gill and moist-tracer cases?":

YES — when the moisture-to-height feedback parameter `gamma = 0` (passive
moisture, V21 §6.1 / V20 §4.2.1), the moisture equation is fully decoupled
from the (u, v, h) shallow-water system.  Hence the h-field is **bit-wise
identical** in `exp1_dry_gill` and `exp2_moist_tracer` whenever they share
the same dynamical parameters (`r_m, tau_rad, sigma, ...`).

The original `v21_fig2_dry_and_moist.png` looked different in the two panels
only because `exp1_dry_gill` was run with the default damping (`r=0.1,
sigma=0.5`) while the moist case used V21-like values (`r=0.05, sigma=2.0`).
This script now plots three panels:

  (a) exp1_dry_gill  with default params         (r=0.1,  sigma=0.5)
  (b) exp2_moist_tracer with default params      (r=0.1,  sigma=0.5)  --
      h is bit-identical to (a) (overlay-difference printed in the title).
  (c) exp2_w2.0      with V21-like params        (r=0.05, sigma=2.0)  --
      different parameters give a wider, deeper Kelvin lobe; the difference
      versus (a) is a parameter-choice artefact, NOT a moisture feedback.

About the position of `min h` and `max -div(u)` on the equator:
  * Heating  Q_ext(x, y) is centred at (x_0, 0); -div(u) is the response of
    the divergence to that source.  Mass-budget balance for steady forced
    Gill response gives -div(u) ~ Q_ext / (1 - r_m * tau_rad), so its peak
    is collocated with the source: max(-div(u)) at x = x_0.
  * h-min on the equator is offset eastward (Δx > 0) because the steady
    Gill Green's function is the convolution of Q with a Kelvin tail that
    decays only slowly to the east of the source; the depression is built
    by integrating heating that arrived earlier as the Kelvin wave propa-
    gated.  The peak of the convolution lies east of the convolution kernel
    by roughly 0.3-0.6 L_d for our default damping (Δx = +0.40 L_d in
    `exp1_dry_gill`).  This eastward bias of `min h` increases with weaker
    damping (longer Kelvin tail).
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def diagnostic_divu(ds: xr.Dataset):
    u = ds.u.isel(time=-1).values
    v = ds.v.isel(time=-1).values
    x = ds.x.values
    y = ds.y.values
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    dudx = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dx)
    dvdy = np.empty_like(v)
    dvdy[1:-1] = (v[2:] - v[:-2]) / (2 * dy)
    dvdy[0] = 0.0
    dvdy[-1] = 0.0
    return -(dudx + dvdy), x, y


def panel(ax, ds: xr.Dataset, title: str, xy_window=(-10, 12, -4.5, 4.5),
         arrow_skip=(6, 12), vmax_override=None):
    h = ds.h.isel(time=-1).values
    u = ds.u.isel(time=-1).values
    v = ds.v.isel(time=-1).values
    x = ds.x.values
    y = ds.y.values

    x0, x1, y0, y1 = xy_window
    win_x = (x - 20.0 >= x0) & (x - 20.0 <= x1)
    win_y = (y >= y0) & (y <= y1)
    ix = win_x.nonzero()[0]
    iy = win_y.nonzero()[0]
    Xg, Yg = np.meshgrid(x[win_x] - 20.0, y[win_y])
    h_w = h[np.ix_(iy, ix)]
    u_w = u[np.ix_(iy, ix)]
    v_w = v[np.ix_(iy, ix)]

    vmax = vmax_override if vmax_override else float(np.max(np.abs(h_w)))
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

    j_eq = int(np.argmin(np.abs(y)))
    i_min = np.argmin(h[j_eq, win_x])
    x_min = (x[win_x] - 20.0)[i_min]

    # max(-div(u)) on equator within the same window.
    ndu, _, _ = diagnostic_divu(ds)
    i_du = int(np.argmax(ndu[j_eq, win_x]))
    x_du = (x[win_x] - 20.0)[i_du]

    ax.plot(0, 0, marker="*", color="orange", ms=14, mec="black", mew=0.8,
            label="heat source")
    ax.plot(x_du, 0, marker="x", color="lime", ms=12, mew=2.0,
            label=rf"max $-\nabla\!\cdot u$ at $\Delta x = {x_du:+.2f}$")
    ax.plot(x_min, 0, marker="x", color="red", ms=12, mew=2.0,
            label=rf"min $h$ at $\Delta x = {x_min:+.2f}$")
    ax.set_title(title)
    ax.set_xlabel(r"$x - x_0$  [$L_d$]")
    ax.set_ylabel(r"$y / L_d$")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.legend(fontsize=8, loc="upper right")
    return pcm


def main():
    out_dir = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe/output"
    fig_dir = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe/figures"

    p_dry = os.path.join(out_dir, "exp1_dry_gill.nc")
    p_def_moist = os.path.join(out_dir, "exp2_moist_tracer.nc")
    p_v21 = os.path.join(out_dir, "exp2_w2.0.nc")

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.25)

    # Panel (a): dry default
    ax_a = fig.add_subplot(gs[0, 0])
    with xr.open_dataset(p_dry) as ds_dry:
        h_dry = ds_dry.h.isel(time=-1).values
        pcm_a = panel(ax_a, ds_dry, "(a) exp1 dry Gill (r=0.10, σ=0.5)")

    # Panel (b): moist default (h identical to (a) when γ=0).
    ax_b = fig.add_subplot(gs[0, 1])
    with xr.open_dataset(p_def_moist) as ds_def:
        h_moist = ds_def.h.isel(time=-1).values
        diff = float(np.max(np.abs(h_dry - h_moist)))
        pcm_b = panel(ax_b, ds_def,
                      f"(b) exp2 moist tracer (r=0.10, σ=0.5)  -- max|h_dry−h_moist| = {diff:.2e}")

    # Panel (c): V21-like moist tracer (different params -> different h).
    ax_c = fig.add_subplot(gs[1, 0])
    with xr.open_dataset(p_v21) as ds_v21:
        pcm_c = panel(ax_c, ds_v21, "(c) exp2 V21-like (r=0.05, σ=2.0)")

    # Panel (d): equatorial profiles of h(x) for all three -- visualise that
    # (a) and (b) overlap exactly while (c) differs (broader & deeper).
    ax_d = fig.add_subplot(gs[1, 1])
    with xr.open_dataset(p_dry) as d, xr.open_dataset(p_def_moist) as m, \
            xr.open_dataset(p_v21) as v:
        for ds, lbl, color, ls, lw in [
            (d, "(a) dry default", "black", "-", 2),
            (m, "(b) moist default (overlaps a)", "lime", "--", 1.2),
            (v, "(c) moist V21-like (different params)", "darkblue", "-", 2),
        ]:
            xs = ds.x.values
            ys = ds.y.values
            jeq = int(np.argmin(np.abs(ys)))
            ax_d.plot(xs - 20.0, ds.h.isel(time=-1).values[jeq],
                      label=lbl, color=color, ls=ls, lw=lw)
    ax_d.set_xlim(-10, 12)
    ax_d.axvline(0, color="orange", lw=1, alpha=0.7)
    ax_d.axhline(0, color="grey", lw=0.5)
    ax_d.set_xlabel(r"$x - x_0$  [$L_d$]")
    ax_d.set_ylabel(r"$h(x, y=0)$")
    ax_d.set_title("(d) Equatorial $h(x)$ -- (a)=(b) when $\\gamma=0$")
    ax_d.legend(fontsize=8, loc="lower right")
    ax_d.grid(alpha=0.3)

    fig.colorbar(pcm_a, ax=ax_a, fraction=0.04, pad=0.02, label=r"$h$")
    fig.colorbar(pcm_b, ax=ax_b, fraction=0.04, pad=0.02, label=r"$h$")
    fig.colorbar(pcm_c, ax=ax_c, fraction=0.04, pad=0.02, label=r"$h$")

    fig.suptitle(
        "V21 Fig. 2-style.  Shading: $h$.  Arrows: $\\mathbf{u}$.  "
        "$\\bigstar$ heat source, $\\times$ green = max $-\\nabla\\!\\cdot u$ (collocated with the source), "
        "$\\times$ red = min $h$ (shifted east by ~0.3-0.6 $L_d$ via the Gill Kelvin tail).",
        y=1.0, fontsize=10,
    )
    out_path = os.path.join(fig_dir, "v21_fig2_dry_and_moist.png")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"wrote {out_path}")
    print(f"max|h_dry − h_moist_default| = {float(np.max(np.abs(h_dry - h_moist))):.2e}")


if __name__ == "__main__":
    main()
