"""V20 (Vallis & Penn 2020) Fig. 4 style — Stage 3 snapshots.

Vallis & Penn (2020) Fig. 4 (PDF p. 8): 2×2 snapshots of height (left) and
rainfall / precipitation (right) at two times.  Axes are in units of 10^7 m
(horizontal about ±0.5, vertical about ±0.4).  Both height and rainfall use
the same filled-contour levels with ticks -0.8, -0.6, …, 0.4.

We plot our Stage 3 run in the same layout: positions are mapped as
    x_{10^7 m} = (x - x_c) * L_d^{(m)} / 10^7
with L_D from V20 §2.2 (we use LD_DIM from the project config, ~6.58×10^5 m).
Nondimensional velocities are converted to m s^{-1} with c = C_DIM for the
quiver key (1.2 m s^{-1} reference as in Fig. 3).

Height and rainfall fields are linearly rescaled into the paper colour range
using global maxima over the plotted window and the two chosen times so both
rows share one colour scale, while colourbar tick labels match V20 exactly.

Note: V20’s rainfall is dimensional precipitation; our C is a model
condensation rate — only the visual scale is matched to the paper bar.
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

HEIGHT_LEVELS = np.linspace(-0.8, 0.4, 7)


def _pkg_path():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _import_dims():
    sys.path.insert(0, _pkg_path())
    from betaplane_swe.config import C_DIM, LD_DIM, T0_DIM  # noqa: E402

    return float(C_DIM), float(LD_DIM), float(T0_DIM)


def find_disturbance_centre(ds, t_target):
    t = ds.time.values
    i = int(np.argmin(np.abs(t - t_target)))
    if "center_h_x" in ds.data_vars:
        cx = float(ds.center_h_x.values[i])
        if not np.isfinite(cx):
            cx = 20.0
    else:
        cx = 20.0
    return cx, i


def _co_moving_slice(
    ds,
    i_t,
    x0_centre,
    Lx,
    LD_DIM: float,
    C_DIM: float,
    window_ld=(-7.0, 7.0, -4.0, 4.0),
):
    """Return X_1e7m, Y_1e7m, h, u (m/s), v (m/s), C on sorted co-moving x."""
    h = ds.h.isel(time=i_t).values
    u = ds.u.isel(time=i_t).values
    v = ds.v.isel(time=i_t).values
    C = ds.C.isel(time=i_t).values
    x = ds.x.values.astype(float)
    y = ds.y.values.astype(float)

    x_rel = (x - x0_centre + Lx / 2.0) % Lx - Lx / 2.0
    order = np.argsort(x_rel)
    x_rel = x_rel[order]
    h = h[:, order]
    u = u[:, order]
    v = v[:, order]
    C = C[:, order]

    x0_ld, x1_ld, y0_ld, y1_ld = window_ld
    mx = (x_rel >= x0_ld) & (x_rel <= x1_ld)
    my = (y >= y0_ld) & (y <= y1_ld)
    ix = mx.nonzero()[0]
    iy = my.nonzero()[0]
    x_ld = x_rel[ix]
    y_m = y[iy]
    X_ld, Y_ld = np.meshgrid(x_ld, y_m)

    X_7 = X_ld * (LD_DIM / 1.0e7)
    Y_7 = Y_ld * (LD_DIM / 1.0e7)

    h_w = h[np.ix_(iy, ix)]
    u_w = u[np.ix_(iy, ix)]
    v_w = v[np.ix_(iy, ix)]
    C_w = C[np.ix_(iy, ix)]
    return X_7, Y_7, h_w, u_w * C_DIM, v_w * C_DIM, C_w


def panel_height(ax, X7, Y7, h_disp, u_m, v_m):
    cf = ax.contourf(
        X7,
        Y7,
        h_disp,
        levels=HEIGHT_LEVELS,
        cmap="RdBu",
        extend="both",
    )
    ax.contour(
        X7,
        Y7,
        h_disp,
        levels=HEIGHT_LEVELS,
        colors="k",
        linewidths=0.3,
        alpha=0.35,
    )
    sy, sx = 4, 6
    Q = ax.quiver(
        X7[::sy, ::sx],
        Y7[::sy, ::sx],
        u_m[::sy, ::sx],
        v_m[::sy, ::sx],
        scale=None,
        scale_units="width",
        width=0.004,
        color="k",
    )
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.4, 0.4)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x\ (10^7\,\mathrm{m})$")
    ax.set_ylabel(r"$y\ (10^7\,\mathrm{m})$")
    return cf, Q


def panel_rain(ax, X7, Y7, r_disp):
    cf = ax.contourf(
        X7,
        Y7,
        r_disp,
        levels=HEIGHT_LEVELS,
        cmap="RdBu",
        extend="max",
    )
    ax.contour(
        X7,
        Y7,
        r_disp,
        levels=HEIGHT_LEVELS,
        colors="k",
        linewidths=0.3,
        alpha=0.35,
    )
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(-0.4, 0.4)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x\ (10^7\,\mathrm{m})$")
    ax.set_ylabel(r"$y\ (10^7\,\mathrm{m})$")
    return cf


def main():
    out_dir = os.path.join(_pkg_path(), "output")
    fig_dir = os.path.join(_pkg_path(), "figures")
    src = os.path.join(out_dir, "exp3_long_tc1.nc")
    if not os.path.exists(src):
        raise FileNotFoundError(src)

    C_DIM, LD_DIM, T0_DIM = _import_dims()

    t_targets = [70.0, 100.0]

    with xr.open_dataset(src) as ds:
        Lx = float(ds.attrs["Lx"])

        # Global scaling factors from raw fields in the co-moving windows.
        h_max = 0.0
        c_max = 0.0
        slices = []
        for t_t in t_targets:
            xc, i_t = find_disturbance_centre(ds, t_t)
            X7, Y7, h_w, u_m, v_m, C_w = _co_moving_slice(
                ds, i_t, xc, Lx, LD_DIM, C_DIM, window_ld=(-7.0, 7.0, -4.0, 4.0)
            )
            h_max = max(h_max, float(np.max(np.abs(h_w))))
            c_max = max(c_max, float(np.max(C_w)))
            slices.append((t_t, xc, i_t, X7, Y7, h_w, u_m, v_m, C_w))

        # Secondary pass: also scan a few times in slice for robust h_max
        for t in np.linspace(40, 104, 20):
            i = int(np.argmin(np.abs(ds.time.values - t)))
            xc, _ = find_disturbance_centre(ds, float(ds.time.values[i]))
            _X7, _Y7, h_w, _u, _v, C_w = _co_moving_slice(
                ds, i, xc, Lx, LD_DIM, C_DIM, window_ld=(-7.0, 7.0, -4.0, 4.0)
            )
            h_max = max(h_max, float(np.max(np.abs(h_w))))
            c_max = max(c_max, float(np.max(C_w)))

        h_max = max(h_max, 1e-9)
        c_max = max(c_max, 1e-12)

        fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0), constrained_layout=True)
        qrefs = []

        for row, (t_t, xc, i_t, X7, Y7, h_w, u_m, v_m, C_w) in enumerate(slices):
            t_actual = float(ds.time.values[i_t])
            t_days = t_actual * T0_DIM / 86400.0

            h_disp = np.clip(h_w * (0.8 / h_max), HEIGHT_LEVELS[0], HEIGHT_LEVELS[-1])
            r_disp = np.clip(C_w * (0.4 / c_max), HEIGHT_LEVELS[0], HEIGHT_LEVELS[-1])

            ax_h = axes[row, 0]
            cf_h, Q = panel_height(ax_h, X7, Y7, h_disp, u_m, v_m)
            qrefs.append((ax_h, Q))
            ax_h.set_title(f"Height\n$t = {t_days:.0f}$ days")

            ax_r = axes[row, 1]
            cf_r = panel_rain(ax_r, X7, Y7, r_disp)
            ax_r.set_title(f"Rainfall\n$t = {t_days:.0f}$ days")

        # One quiver key on the first height panel (paper style).
        ax0, Q0 = qrefs[0]
        ax0.quiverkey(
            Q0,
            0.9,
            0.92,
            1.2,
            r"$1.2\ \mathrm{m\,s^{-1}}$",
            labelpos="N",
            coordinates="axes",
            fontproperties={"size": 9},
        )

        cb_h = fig.colorbar(
            cf_h,
            ax=axes[:, 0],
            fraction=0.046,
            pad=0.02,
            ticks=HEIGHT_LEVELS,
            shrink=0.85,
        )
        cb_h.set_label("Height")
        cb_r = fig.colorbar(
            cf_r,
            ax=axes[:, 1],
            fraction=0.046,
            pad=0.02,
            ticks=HEIGHT_LEVELS,
            shrink=0.85,
        )
        cb_r.set_label("Rainfall")

        fig.suptitle(
            "Vallis & Penn (2020) Fig. 4 style — Stage 3 (γ=0.8, σ=1.5, τ_c=1, C_mag=2)\n"
            rf"Axes in $10^7$ m ($L_d \approx {LD_DIM/1e6:.2f}\times 10^6$ m); "
            "colour bars match V20 tick spacing.",
            fontsize=10,
        )

        out_path = os.path.join(fig_dir, "v20_fig4_stage3_snapshots.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
