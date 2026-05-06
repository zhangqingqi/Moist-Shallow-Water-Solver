"""V21 Fig. 4-style 2D overlay: q as colour shading, -div(u) as contours,
plus equatorial profiles below.  Compares the default (sharp source, strong
damping) against a V21-like configuration (sigma=2, r=0.05).
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def panel(fig, gs_top, gs_bot, ds: xr.Dataset, title: str, vmax=None):
    h = ds.h.isel(time=-1).values
    u = ds.u.isel(time=-1).values
    v = ds.v.isel(time=-1).values
    q = ds.q.isel(time=-1).values
    x = ds.x.values
    y = ds.y.values
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    j_eq = int(np.argmin(np.abs(y)))
    alpha = float(ds.attrs["alpha"])
    q0 = float(ds.attrs["q0"])
    r_m = float(ds.attrs["r_m"])
    qs = q0 * np.exp(-alpha * h)

    def ddx(f):
        return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * dx)

    def ddy(f):
        out = np.empty_like(f)
        out[1:-1] = (f[2:] - f[:-2]) / (2 * dy)
        out[0] = 0.0
        out[-1] = 0.0
        return out

    ndu = -(ddx(u) + ddy(v))
    nduq = -(ddx(u * q) + ddy(v * q))

    # 2D map: q as shading + -div(u) contours
    ax_top = fig.add_subplot(gs_top)
    win_x = (x >= 12) & (x <= 32)
    win_y = (y >= -4) & (y <= 4)
    ix = win_x.nonzero()[0]
    iy = win_y.nonzero()[0]
    Xg, Yg = np.meshgrid(x[win_x] - 20.0, y[win_y])
    qmap = q[np.ix_(iy, ix)]
    ndumap = ndu[np.ix_(iy, ix)]

    qmin, qmax = float(np.nanmin(qmap)), float(np.nanmax(qmap))
    pcm = ax_top.pcolormesh(Xg, Yg, qmap, cmap="YlGnBu", shading="auto",
                            vmin=qmin, vmax=qmax)
    levels = np.linspace(0.05 * ndumap.max(), 0.95 * ndumap.max(), 7)
    cs = ax_top.contour(Xg, Yg, ndumap, levels=levels, colors="black",
                        linewidths=1.0)
    ax_top.clabel(cs, inline=True, fontsize=7, fmt="%.2f")

    # Mark the q peak and -div(u) peak on the equator
    iq_max = int(np.argmax(q[j_eq, win_x]))
    xq_peak = (x[win_x] - 20.0)[iq_max]
    indu_max = int(np.argmax(ndu[j_eq, win_x]))
    xndu_peak = (x[win_x] - 20.0)[indu_max]
    ax_top.plot([xndu_peak], [0], marker="x", color="red", ms=12, mew=2.5,
                label=rf"$-\nabla\!\cdot\!u$ max (Δx={xndu_peak:+.2f})")
    ax_top.plot([xq_peak], [0], marker="o", color="orange", ms=10, mew=1.5,
                mec="black", label=rf"$q$ max (Δx={xq_peak:+.2f})")
    ax_top.axhline(0, color="0.5", lw=0.4, alpha=0.5)
    ax_top.axvline(0, color="0.5", lw=0.4, alpha=0.5)
    ax_top.set_xlim(-8, 12)
    ax_top.set_ylim(-4, 4)
    ax_top.set_ylabel(r"$y / L_d$")
    ax_top.set_title(title)
    ax_top.legend(fontsize=8, loc="upper right")
    fig.colorbar(pcm, ax=ax_top, fraction=0.04, pad=0.02, label=r"$q$")

    # Equatorial profile: q (filled), q_s (dashed) and -div(u) (right axis)
    ax_bot = fig.add_subplot(gs_bot, sharex=ax_top)
    ax_bot.plot(x[win_x] - 20.0, q[j_eq, win_x], "-", lw=2.0, color="C0", label=r"$q$")
    ax_bot.plot(x[win_x] - 20.0, qs[j_eq, win_x], "--", lw=1.2, color="C1", label=r"$q_s$")
    ax_bot.set_xlabel(r"$x - x_0$  [$L_d$]")
    ax_bot.set_ylabel("specific humidity", color="C0")
    ax_bot.tick_params(axis="y", labelcolor="C0")
    ax_bot.axvline(0, color="0.5", lw=0.4, alpha=0.5)
    ax_bot.axvline(xndu_peak, color="red", lw=0.8, ls=":")
    ax_bot.axvline(xq_peak, color="orange", lw=0.8, ls=":")
    ax_bot.set_xlim(-8, 12)
    ax_bot.grid(alpha=0.3)
    ax_bot.legend(loc="upper left", fontsize=8)

    ax_b2 = ax_bot.twinx()
    ax_b2.plot(x[win_x] - 20.0, ndu[j_eq, win_x], "-", lw=1.5, color="black",
               label=r"$-\nabla\!\cdot\!u$")
    ax_b2.plot(x[win_x] - 20.0, nduq[j_eq, win_x], "--", lw=1.0, color="C2",
               label=r"$-\nabla\!\cdot\!(uq)$")
    ax_b2.set_ylabel(r"convergence", color="black")
    ax_b2.legend(loc="upper right", fontsize=8)


def main():
    out_dir = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe/output"
    fig_dir = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe/figures"
    paths = [
        ("default: r=0.1, sigma=0.5 (sharp source)", os.path.join(out_dir, "exp2_moist_tracer.nc")),
        ("V21-like: r=0.05, sigma=2.0",              os.path.join(out_dir, "exp2_w2.0.nc")),
    ]

    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.6, 1.0], hspace=0.35, wspace=0.3)
    for k, (title, p) in enumerate(paths):
        if not os.path.exists(p):
            print(f"missing: {p}", file=sys.stderr)
            continue
        with xr.open_dataset(p) as ds:
            panel(fig, gs[0, k], gs[1, k], ds, title)
    fig.suptitle("V21 Fig. 4-style: $q$ shading + $-\\nabla\\cdot u$ contours; equatorial profiles below",
                 y=0.99)
    out_path = os.path.join(fig_dir, "stage2_v21_fig4_2d.png")
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
