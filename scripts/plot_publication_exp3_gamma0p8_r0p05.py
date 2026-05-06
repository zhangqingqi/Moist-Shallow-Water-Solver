"""Publication plots for exp3_long_R5_maxsmooth_sigma1_gamma0p8_r0p05.

Produces three figures inside
``figures/exp3_long_R5_maxsmooth_sigma1_gamma0p8_r0p05/``:

* ``center_track.png``      -- centre tracks of -h, C, Q_L (zonal centroid)
* ``hovmoller_h_eq.png``    -- Hovmoller of h on the equator
* ``v21_fig5_moist.png``    -- V21 Fig. 5 reproduction (moist only).
                               Both panels share q shading; left has uq arrows
                               with max(-div(uq)) marked, right has u arrows
                               with max(-div(u)) marked.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


ROOT = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe"
CASE = "exp3_long_R5_maxsmooth_sigma1_gamma0p8_r0p05"
NC_PATH = os.path.join(ROOT, "output", f"{CASE}.nc")
FIG_DIR = os.path.join(ROOT, "figures", CASE)
os.makedirs(FIG_DIR, exist_ok=True)


# ----- helpers ---------------------------------------------------------------

def _ddx(f: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2 * dx)


def _ddy(f: np.ndarray, dy: float) -> np.ndarray:
    out = np.empty_like(f)
    out[1:-1] = (f[2:] - f[:-2]) / (2 * dy)
    out[0] = 0.0
    out[-1] = 0.0
    return out


def _peak_loc(field, x, y, x_window, y_window=(-3.0, 3.0)):
    mx = (x >= x_window[0]) & (x <= x_window[1])
    my = (y >= y_window[0]) & (y <= y_window[1])
    sub = field[np.ix_(my.nonzero()[0], mx.nonzero()[0])]
    j, i = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return float(x[mx][i]), float(y[my][j])


def _div_max_tracks(ds: xr.Dataset, y_lim: float = 3.0):
    """Per-time argmax of -div(u) and -div(uq) within |y| <= y_lim.

    Returns two arrays of shape (nt,) with the x-coordinate of the maximum.
    """
    x = ds["x"].values
    y = ds["y"].values
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    u = ds["u"].values
    v = ds["v"].values
    q = ds["q"].values
    nt = u.shape[0]
    cx_du = np.full(nt, np.nan)
    cx_duq = np.full(nt, np.nan)
    my = np.abs(y) <= y_lim
    for i in range(nt):
        ndu = -(_ddx(u[i], dx) + _ddy(v[i], dy))
        nduq = -(_ddx(u[i] * q[i], dx) + _ddy(v[i] * q[i], dy))
        sub_u = ndu[my, :]
        sub_uq = nduq[my, :]
        _, ix_u = np.unravel_index(int(np.argmax(sub_u)), sub_u.shape)
        _, ix_uq = np.unravel_index(int(np.argmax(sub_uq)), sub_uq.shape)
        cx_du[i] = float(x[ix_u])
        cx_duq[i] = float(x[ix_uq])
    return cx_du, cx_duq


# ----- 1. centroid track -----------------------------------------------------

def plot_center_track(ds: xr.Dataset, out_path: str,
                      t_window=(10.0, 40.0)) -> None:
    t = ds["time"].values
    cx_du, cx_duq = _div_max_tracks(ds, y_lim=3.0)

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(t, ds["center_C_x"].values, label=r"centre of $C$",
            lw=1.6, color="tab:orange")
    ax.plot(t, ds["center_Q_x"].values, label=r"centre of $Q_L$",
            lw=1.4, ls="--", color="tab:green")
    ax.plot(t, cx_du, label=r"max $-\nabla\!\cdot u$",
            lw=1.6, color="tab:red")
    ax.plot(t, cx_duq, label=r"max $-\nabla\!\cdot(uq)$",
            lw=1.6, ls=":", color="tab:purple")

    t_spin = float(ds.attrs.get("T_spinup", -1.0))
    if t_spin >= 0.0:
        ax.axvline(t_spin, color="0.4", ls=":", lw=1.0,
                   label=fr"$T_{{\rm spinup}}={t_spin:g}$")

    # Zoom to highlight the small but consistent eastward offset of
    # max(-div(uq)) (purple) vs max(-div(u)) (red).
    t_lo, t_hi = t_window
    in_win = (t >= t_lo) & (t <= t_hi)
    if in_win.any():
        ys = np.concatenate([cx_du[in_win], cx_duq[in_win],
                             ds["center_C_x"].values[in_win],
                             ds["center_Q_x"].values[in_win]])
        ys = ys[np.isfinite(ys)]
        if ys.size:
            pad = 0.5
            ax.set_ylim(float(np.min(ys)) - pad, float(np.max(ys)) + pad)
    ax.set_xlim(t_lo, t_hi)

    ax.set_xlabel(r"$t / T_0$")
    ax.set_ylabel(r"$x / L_d$")
    ax.set_title(fr"Zonal centroid tracks ($t \in [{t_lo:g},{t_hi:g}]$)")
    ax.legend(loc="best", frameon=False, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ----- 2. Hovmoller of h on equator -----------------------------------------

def plot_hovmoller_h_eq(ds: xr.Dataset, out_path: str) -> None:
    y = ds["y"].values
    j_eq = int(np.argmin(np.abs(y)))
    h_eq = ds["h"].values[:, j_eq, :]
    x = ds["x"].values
    t = ds["time"].values
    vmax = float(np.percentile(np.abs(h_eq), 99))
    vmax = max(vmax, 1e-6)

    fig, ax = plt.subplots(figsize=(8, 5.2))
    pcm = ax.pcolormesh(x, t, h_eq, cmap="RdBu_r",
                        vmin=-vmax, vmax=vmax,
                        shading="auto", rasterized=True)
    fig.colorbar(pcm, ax=ax, label=r"$h$")
    ax.set_xlabel(r"$x / L_d$")
    ax.set_ylabel(r"$t / T_0$")
    ax.set_title(f"{CASE}: $h(x, y=0, t)$")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ----- 3. V21 Fig. 5 -- moist only, q shading -------------------------------

def _panel_qshading(ax, ds: xr.Dataset, ti: int, mode: str,
                    x0: float, title: str,
                    xy_window=(-12.0, 14.0, -4.5, 4.5),
                    arrow_skip=(7, 14),
                    q_lim=None):
    """One panel of v21 Fig.5: q shading + (uq or u) arrows + convergence cross.

    `mode` in {"uq", "u"}.
    `x0` is the heat-source x position used to centre the panel.
    """
    x = ds["x"].values
    y = ds["y"].values
    Lx = float(ds.attrs["Lx"])
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])

    h = ds["h"].isel(time=ti).values
    u = ds["u"].isel(time=ti).values
    v = ds["v"].isel(time=ti).values
    q = ds["q"].isel(time=ti).values

    # Centre x on the heat source (apply periodic shift) so the window stays
    # well within the box even if the heater wraps.
    xs = x - x0
    xs = (xs + Lx / 2.0) % Lx - Lx / 2.0
    order = np.argsort(xs)
    xs = xs[order]
    h = h[:, order]
    u = u[:, order]
    v = v[:, order]
    q = q[:, order]

    x_lo, x_hi, y_lo, y_hi = xy_window
    win_x = (xs >= x_lo) & (xs <= x_hi)
    win_y = (y >= y_lo) & (y <= y_hi)
    ix = win_x.nonzero()[0]
    iy = win_y.nonzero()[0]
    Xg, Yg = np.meshgrid(xs[win_x], y[win_y])
    q_w = q[np.ix_(iy, ix)]
    u_w = u[np.ix_(iy, ix)]
    v_w = v[np.ix_(iy, ix)]

    # Match the gif's q colormap (BrBG) and global limits (0.5/99.5 percentile
    # over all times) so this panel reads on the same scale as the animation.
    if q_lim is None:
        vmin = float(np.percentile(q_w, 1))
        vmax = float(np.percentile(q_w, 98))
    else:
        vmin, vmax = q_lim
    pcm = ax.pcolormesh(Xg, Yg, q_w, cmap="BrBG", shading="auto",
                        vmin=vmin, vmax=vmax)

    # Divergences on the (shifted) full grid -- ddx is periodic, ddy uses
    # one-sided edges via _ddy.
    ndu = -(_ddx(u, dx) + _ddy(v, dy))
    nduq = -(_ddx(u * q, dx) + _ddy(v * q, dy))

    if mode == "uq":
        Us = (u_w * q_w)[::arrow_skip[0], ::arrow_skip[1]]
        Vs = (v_w * q_w)[::arrow_skip[0], ::arrow_skip[1]]
        peak_x, peak_y = _peak_loc(nduq, xs, y,
                                   x_window=(x_lo + 1.0, x_hi - 1.0))
        peak_lbl = (rf"max $-\nabla\!\cdot\!(uq)$ "
                    rf"($\Delta x = {peak_x:+.2f}$)")
        arrow_lbl = r"$\mathbf{u}q$"
    else:
        Us = u_w[::arrow_skip[0], ::arrow_skip[1]]
        Vs = v_w[::arrow_skip[0], ::arrow_skip[1]]
        peak_x, peak_y = _peak_loc(ndu, xs, y,
                                   x_window=(x_lo + 1.0, x_hi - 1.0))
        peak_lbl = (rf"max $-\nabla\!\cdot u$ "
                    rf"($\Delta x = {peak_x:+.2f}$)")
        arrow_lbl = r"$\mathbf{u}$"

    Xs = Xg[::arrow_skip[0], ::arrow_skip[1]]
    Ys = Yg[::arrow_skip[0], ::arrow_skip[1]]
    speed = np.hypot(Us, Vs)
    smax = float(np.max(speed)) if speed.size else 1.0
    ax.quiver(Xs, Ys, Us, Vs, scale=smax * 12.0,
              color="black", width=0.0035, alpha=0.85)

    ax.plot(0, 0, marker="*", color="orange", ms=15,
            mec="black", mew=0.8, label="heat source")
    ax.plot(peak_x, peak_y, marker="x", color="red", ms=14, mew=2.5,
            label=peak_lbl)
    ax.set_title(rf"{title} - arrows: {arrow_lbl}")
    ax.set_xlabel(r"$x - x_0$  [$L_d$]")
    ax.set_ylabel(r"$y / L_d$")
    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper right")
    return pcm


def plot_v21_fig5_moist(ds: xr.Dataset, out_path: str,
                        snapshot_t: float = 80.0) -> None:
    t = ds["time"].values
    ti = int(np.argmin(np.abs(t - snapshot_t)))
    t_snap = float(t[ti])
    cQ = float(ds["center_Q_x"].values[ti])
    if not np.isfinite(cQ):
        # fall back to fixed source location
        cQ = 20.0

    gamma = float(ds.attrs.get("gamma", float("nan")))
    r_m = float(ds.attrs.get("r_m", float("nan")))
    sigma = float(ds.attrs.get("moving_sx", float("nan")))
    title_base = (rf"Moist Gill ($r={r_m:g}$, $\sigma={sigma:g}$, "
                  rf"$\gamma={gamma:g}$, $t={t_snap:g}$)")

    # Global q limits (matches make_state_gif.py: 0.5 / 99.5 percentile).
    q_full = ds["q"].values
    q_lim = (float(np.nanpercentile(q_full, 0.5)),
             float(np.nanpercentile(q_full, 99.5)))

    fig, axes = plt.subplots(2, 1, figsize=(11, 7.2))
    pa = _panel_qshading(axes[0], ds, ti, "uq", cQ, title_base, q_lim=q_lim)
    pb = _panel_qshading(axes[1], ds, ti, "u",  cQ, title_base, q_lim=q_lim)
    fig.colorbar(pa, ax=axes[0], fraction=0.025, pad=0.02, label=r"$q$")
    fig.colorbar(pb, ax=axes[1], fraction=0.025, pad=0.02, label=r"$q$")

    fig.suptitle(
        "V21 Fig. 5-style.  Shading: $q$.  Arrows: moisture flux $\\mathbf{u}q$ (top) or wind $\\mathbf{u}$ (bottom).  "
        "Markers: heat source ($\\bigstar$, at moving $Q_L$ centre), "
        "max convergence ($\\times$, follows the field of the panel).",
        y=1.0, fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


# ----- main ------------------------------------------------------------------

def main() -> None:
    ds = xr.open_dataset(NC_PATH)
    plot_center_track(ds, os.path.join(FIG_DIR, "center_track.png"))
    plot_hovmoller_h_eq(ds, os.path.join(FIG_DIR, "hovmoller_h_eq.png"))
    plot_v21_fig5_moist(ds, os.path.join(FIG_DIR, "v21_fig5_moist.png"),
                        snapshot_t=80.0)


if __name__ == "__main__":
    main()
