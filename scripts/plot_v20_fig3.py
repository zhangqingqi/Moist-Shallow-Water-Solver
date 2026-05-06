"""V20 (Vallis & Penn 2020) Fig. 3 — match paper plotting style.

Vallis & Penn (2020) Fig. 3 (PDF p. 7): passive moisture Gill response on the
equatorial beta-plane.

Paper layout (from figure):
  (a) Height: colour-filled contours + wind vectors.  Axes x/L_d, y/L_d in
      [-6, 6] × [-3, 3].  Colour scale matches Fig. 4 height bar: -0.8 … 0.4
      in steps of 0.2 (m s^{-1} reference arrow for wind printed separately).
  (b) Relative humidity q/q* (filled contours), ticks 0.70, 0.76, …, 1.00;
      darkest blue = saturation.  White contours: absolute-humidity anomaly
      q/q0 − 1.

Our fields are nondimensional (h with c=1, u with c=1).  We linearly rescale
each panel’s height to the paper colour range using max|h| in the window so
the depression fills the bar like the publication, while keeping tick labels
identical to V20.  Wind arrows are drawn in m s^{-1} using c = C_DIM.
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

# Paper-matched colour levels (V20 Fig. 4 height / Fig. 3 style).
HEIGHT_LEVELS = np.linspace(-0.8, 0.4, 7)  # -0.8, -0.6, …, 0.4
RH_LEVELS = np.array([0.70, 0.76, 0.82, 0.88, 0.94, 1.00])


def _pkg_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _import_dims():
    sys.path.insert(0, _pkg_path())
    from betaplane_swe.config import C_DIM  # noqa: E402

    return float(C_DIM)


def main():
    C_DIM = _import_dims()

    out_dir = os.path.join(_pkg_path(), "output")
    fig_dir = os.path.join(_pkg_path(), "figures")
    src = os.path.join(out_dir, "exp2_w2.0.nc")
    if not os.path.exists(src):
        raise FileNotFoundError(src)

    with xr.open_dataset(src) as ds:
        h = ds.h.isel(time=-1).values
        u = ds.u.isel(time=-1).values
        v = ds.v.isel(time=-1).values
        q = ds.q.isel(time=-1).values
        x = ds.x.values
        y = ds.y.values
        alpha = float(ds.attrs.get("alpha", 0.5))
        q0 = float(ds.attrs.get("q0", 1.0))

    x0 = x - 20.0
    mx = (x0 >= -6.0) & (x0 <= 6.0)
    my = (y >= -3.0) & (y <= 3.0)
    ix = mx.nonzero()[0]
    iy = my.nonzero()[0]
    Xg, Yg = np.meshgrid(x0[mx], y[my])
    h_w = h[np.ix_(iy, ix)]
    u_w = u[np.ix_(iy, ix)]
    v_w = v[np.ix_(iy, ix)]
    q_w = q[np.ix_(iy, ix)]
    qs_w = q0 * np.exp(-alpha * h_w)
    rh_w = q_w / np.maximum(qs_w, 1e-9)
    qan_w = q_w / q0 - 1.0

    # Rescale h into V20 colour range (same tick labels as the paper).
    h_amp = float(np.max(np.abs(h_w)))
    if h_amp < 1e-12:
        h_amp = 1.0
    h_disp = np.clip(h_w * (0.8 / h_amp), HEIGHT_LEVELS[0], HEIGHT_LEVELS[-1])

    u_m = u_w * C_DIM
    v_m = v_w * C_DIM

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), constrained_layout=True)

    # ---- (a) Height + wind (V20: filled contours, RdBu-style diverging bar)
    ax = axes[0]
    cf = ax.contourf(
        Xg,
        Yg,
        h_disp,
        levels=HEIGHT_LEVELS,
        cmap="RdBu",
        extend="both",
    )
    ax.contour(
        Xg,
        Yg,
        h_disp,
        levels=HEIGHT_LEVELS,
        colors="k",
        linewidths=0.35,
        alpha=0.35,
    )
    skip_y, skip_x = 4, 6
    Q = ax.quiver(
        Xg[::skip_y, ::skip_x],
        Yg[::skip_y, ::skip_x],
        u_m[::skip_y, ::skip_x],
        v_m[::skip_y, ::skip_x],
        scale=None,
        scale_units="width",
        width=0.0045,
        color="k",
    )
    ax.quiverkey(
        Q,
        0.92,
        0.92,
        1.2,
        r"$1.2\ \mathrm{m\,s^{-1}}$",
        labelpos="N",
        coordinates="axes",
        fontproperties={"size": 9},
    )
    ax.set_aspect("equal")
    ax.set_xlim(-6, 6)
    ax.set_ylim(-3, 3)
    ax.set_xlabel(r"$x/L_d$")
    ax.set_ylabel(r"$y/L_d$")
    ax.set_title("(a) Height")
    cb0 = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.02, ticks=HEIGHT_LEVELS)
    cb0.set_label("Height")

    # ---- (b) RH + q/q0−1 white contours (V20: Blues, saturation = dark blue)
    ax = axes[1]
    cf2 = ax.contourf(
        Xg,
        Yg,
        rh_w,
        levels=RH_LEVELS,
        cmap="Blues",
        extend="min",
    )
    ax.contour(
        Xg,
        Yg,
        rh_w,
        levels=RH_LEVELS,
        colors="k",
        linewidths=0.25,
        alpha=0.25,
    )
    q_lo, q_hi = float(np.min(qan_w)), float(np.max(qan_w))
    span = max(abs(q_lo), abs(q_hi), 0.06)
    qan_lv = np.linspace(-span, span, 11)
    ax.contour(
        Xg,
        Yg,
        qan_w,
        levels=qan_lv,
        colors="white",
        linewidths=0.75,
        linestyles="-",
    )
    ax.set_aspect("equal")
    ax.set_xlim(-6, 6)
    ax.set_ylim(-3, 3)
    ax.set_xlabel(r"$x/L_d$")
    ax.set_ylabel(r"$y/L_d$")
    ax.set_title(r"(b) Relative humidity $q/q^*$ (shading) and $q/q_0-1$ (white)")
    cb1 = fig.colorbar(cf2, ax=ax, fraction=0.046, pad=0.02, ticks=RH_LEVELS)
    cb1.set_label(r"$q/q^*$")

    fig.suptitle(
        "Vallis & Penn (2020) Fig. 3 style — passive moisture, exp2 (r=0.05, σ=2.0, γ=0)",
        fontsize=11,
    )

    out_path = os.path.join(fig_dir, "v20_fig3_passive_moisture.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
