"""V21 Fig. 4-style diagnostic: q, q_s, -div(u), -div(u q), -div(u q_s) along
the equator for Stage 2 runs.

Plots two panels: the strong-damping run (`exp2_moist_tracer`) and the
weak-damping run (`exp2_weakdamp`).  Shows that with weak damping the Kelvin
lobe extends further east, and the centroid of -div(u q) sits noticeably east
of the centroid of -div(u) -- this is the V21 §4.1 / Fig. 4(b) offset.
"""

from __future__ import annotations

import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


def diagnostics(ds: xr.Dataset):
    """Return (x, q, qs, ndu, nduq, nduqs, alpha, r_m, tau_rad, h)."""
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
    tau_rad = float(ds.attrs["tau_rad"])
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
    nduqs = -(ddx(u * qs) + ddy(v * qs))
    return x, q[j_eq], qs[j_eq], ndu[j_eq], nduq[j_eq], nduqs[j_eq], alpha, r_m, tau_rad, h[j_eq]


def centroid_1d(field: np.ndarray, x: np.ndarray, mask: np.ndarray, thr: float = 0.1) -> float:
    s = field[mask].copy()
    fmax = s.max()
    if fmax <= 0:
        return float("nan")
    s = np.where(s > thr * fmax, s - thr * fmax, 0.0)
    if s.sum() == 0:
        return float("nan")
    return float((s * x[mask]).sum() / s.sum())


def make_panel(ax_top, ax_bot, ds: xr.Dataset, title: str):
    x, q, qs, ndu, nduq, nduqs, alpha, r_m, tau_rad, heq = diagnostics(ds)
    x0 = 20.0
    Lx = float(ds.attrs["Lx"])
    win = (x >= x0 - 8) & (x <= x0 + 12)

    # Centroids over the convergence window so the wings dominate; use a low
    # threshold so the eastward Kelvin-lobe tail contributes.
    win_c = (x >= x0 - 6) & (x <= x0 + 8)
    cu = centroid_1d(ndu, x, win_c, thr=0.05)
    cuq = centroid_1d(nduq, x, win_c, thr=0.05)
    cuqs = centroid_1d(nduqs, x, win_c, thr=0.05)
    iq_max = int(np.argmax(q[win]))
    xq_peak = x[win][iq_max]
    indu_max = int(np.argmax(ndu[win]))
    xndu_peak = x[win][indu_max]

    # --- Top panel: q (solid), q_s (dashed), normalized to q_s,max
    ax_top.plot(x[win] - x0, q[win], "-", lw=2.0, color="C0", label=r"$q$")
    ax_top.plot(x[win] - x0, qs[win], "--", lw=1.4, color="C1", label=r"$q_s$")
    ax_top.axvline(0, color="0.6", lw=0.8, ls=":", label="heating centre")
    ax_top.axvline(xndu_peak - x0, color="k", lw=0.8, ls="-", alpha=0.6,
                   label=rf"$-\nabla\!\cdot\!u$ peak (Δx={xndu_peak - x0:+.2f})")
    ax_top.axvline(xq_peak - x0, color="C0", lw=0.8, ls="--", alpha=0.6,
                   label=rf"$q$ peak (Δx={xq_peak - x0:+.2f})")
    ax_top.set_xlim(-8, 12)
    ax_top.set_ylabel("specific humidity")
    ax_top.set_title(title)
    ax_top.legend(fontsize=9, loc="lower right")
    ax_top.grid(alpha=0.3)

    # --- Bottom panel: -div(u), -div(uq), -div(uqs), normalized to their max
    fac_u = ndu[win].max()
    fac_uq = nduq[win].max()
    fac_uqs = nduqs[win].max()
    ax_bot.plot(x[win] - x0, ndu[win] / fac_u, "-", lw=2.0, color="k",
                label=r"$-\nabla\!\cdot\!u$")
    ax_bot.plot(x[win] - x0, nduq[win] / fac_uq, "-", lw=1.6, color="C2",
                label=r"$-\nabla\!\cdot\!(uq)$")
    ax_bot.plot(x[win] - x0, nduqs[win] / fac_uqs, "--", lw=1.6, color="C3",
                label=r"$-\nabla\!\cdot\!(uq_s)$")
    ax_bot.axvline(0, color="0.6", lw=0.8, ls=":")
    ax_bot.axvline(cu - x0, color="k", lw=0.8, ls="-", alpha=0.6)
    ax_bot.axvline(cuq - x0, color="C2", lw=0.8, ls="-", alpha=0.6)
    ax_bot.axvline(cuqs - x0, color="C3", lw=0.8, ls="--", alpha=0.6)
    ax_bot.set_xlim(-8, 12)
    ax_bot.set_xlabel(r"$x - x_0$  [$L_d$]")
    ax_bot.set_ylabel("normalized convergence")
    ax_bot.legend(fontsize=9, loc="upper right")
    ax_bot.grid(alpha=0.3)

    # Annotate offsets
    ax_bot.text(
        0.02, 0.96,
        (
            rf"$\alpha = {alpha:g}$,  $r = {r_m:g}$,  $\tau_{{\rm rad}} = {tau_rad:g}$"
            "\n"
            rf"$x_c[-\nabla\!\cdot\!u] = {cu - x0:+.3f}$"
            "\n"
            rf"$x_c[-\nabla\!\cdot\!(uq)] = {cuq - x0:+.3f}$  (Δ = {cuq - cu:+.3f})"
            "\n"
            rf"$x_c[-\nabla\!\cdot\!(uq_s)] = {cuqs - x0:+.3f}$  (Δ = {cuqs - cu:+.3f})"
        ),
        ha="left", va="top", transform=ax_bot.transAxes, fontsize=8,
        bbox=dict(facecolor="white", edgecolor="0.6", alpha=0.85),
    )


def main():
    out_dir = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe/output"
    fig_dir = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe/figures"
    paths = [
        ("default: r=0.1, sigma=0.5 (sharp source)", os.path.join(out_dir, "exp2_moist_tracer.nc")),
        ("r=0.05, sigma=1.5",                        os.path.join(out_dir, "exp2_w1.5.nc")),
        ("r=0.05, sigma=2.0  (V21-like)",            os.path.join(out_dir, "exp2_w2.0.nc")),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 8), sharex="col")
    for k, (title, p) in enumerate(paths):
        if not os.path.exists(p):
            print(f"missing: {p}", file=sys.stderr)
            continue
        with xr.open_dataset(p) as ds:
            make_panel(axes[0, k], axes[1, k], ds, title)
    fig.suptitle("V21 Fig. 4-style diagnostic: q, q_s and convergence (Stage 2)", y=0.995)
    fig.tight_layout()
    out_path = os.path.join(fig_dir, "stage2_v21_fig4_compare.png")
    fig.savefig(out_path, dpi=130)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
