#!/usr/bin/env python3
"""Estimate k1, k2, Delta X from theory scalings and compare ODE tracks to sim.

Theory (Vallis MJO toy, user closure)
-------------------------------------
    k1 = (H_bar * U_x) / H
    k2 = U_x
    Delta X = L / pi,   L = sigma (heater half-width in L_d units)

Default scaling (per ExtHeating / PhysicalParams in config.py)
--------------------------------------------------------------
    H_bar = 1   (resting nondimensional depth)
    H       = h0 / tau_rad   with h0 = ext-heating amp, tau_rad from the run

U_x is still taken from the simulation: time mean of max_x(-div(u)) on the
equator over a time window.

Alternative: --h-pert-mode equator_max recovers H from mean max(-h) on the
equator (empirical depression strength).

Usage
-----
    python scripts/theory_k_from_fields_exp3.py --nc output/<run>.nc \\
        --figure-dir figures/<run_name>
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Callable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from betaplane_swe.grid import divergence  # noqa: E402


def unwrap_periodic(x: np.ndarray, Lx: float) -> np.ndarray:
    x = np.asarray(x, dtype=float).copy()
    for i in range(1, len(x)):
        if not np.isfinite(x[i]) or not np.isfinite(x[i - 1]):
            continue
        dx = x[i] - x[i - 1]
        dx = (dx + 0.5 * Lx) % Lx - 0.5 * Lx
        x[i] = x[i - 1] + dx
    return x


def rk4_step(
    f: Callable[[float, np.ndarray], np.ndarray],
    y: np.ndarray,
    t: float,
    dt: float,
) -> Tuple[np.ndarray, float]:
    k1 = f(t, y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt, y + dt * k3)
    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), t + dt


def mean_max_neg_div_equator(
    ds: xr.Dataset, *, t0: float, t1: float
) -> Tuple[float, int]:
    t = ds["time"].values
    idx = np.where((t >= t0) & (t <= t1))[0]
    y = ds["y"].values
    j_eq = int(np.argmin(np.abs(y)))
    dx = float(ds.attrs["dx"])
    dy = float(ds.attrs["dy"])
    Ux_list: list[float] = []
    for ti in idx:
        u = ds["u"].isel(time=ti).values
        v = ds["v"].isel(time=ti).values
        div = divergence(u, v, dx, dy)
        Ux_list.append(float(np.max(-div[j_eq, :])))
    return float(np.mean(Ux_list)), j_eq


def mean_max_neg_h_equator(
    ds: xr.Dataset, *, t0: float, t1: float
) -> Tuple[float, int]:
    t = ds["time"].values
    idx = np.where((t >= t0) & (t <= t1))[0]
    y = ds["y"].values
    j_eq = int(np.argmin(np.abs(y)))
    H_list: list[float] = []
    for ti in idx:
        h = ds["h"].isel(time=ti).values
        H_list.append(float(np.max(-h[j_eq, :])))
    return float(np.mean(H_list)), j_eq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--nc",
        default=os.path.join(_ROOT, "output", "exp3_long_R5_maxsmooth.nc"),
        help="Path to exp3 NetCDF",
    )
    ap.add_argument(
        "--figure-dir",
        default=None,
        help="Where to write figure + summary (default: figures/<nc basename>)",
    )
    ap.add_argument("--t-window-lo", type=float, default=30.0)
    ap.add_argument("--t-window-hi", type=float, default=90.0)
    ap.add_argument("--t-ic", type=float, default=30.0)
    ap.add_argument("--sigma", type=float, default=1.5, help="L in Delta X = L/pi")
    ap.add_argument(
        "--h-bar",
        type=float,
        default=1.0,
        help="Fixed H_bar in k1 = H_bar * U_x / H (default: 1)",
    )
    ap.add_argument(
        "--h-pert-mode",
        choices=("ext_heating", "equator_max"),
        default="ext_heating",
        help="H = amp/tau_rad (ext_heating) or mean max(-h) on equator",
    )
    ap.add_argument(
        "--ext-amp",
        type=float,
        default=1.0,
        help="h0 = ExtHeating.amp when h-pert-mode=ext_heating",
    )
    args = ap.parse_args()

    ds = xr.open_dataset(args.nc)
    Lx = float(ds.attrs["Lx"])
    t = ds["time"].values
    tau_rad = float(ds.attrs["tau_rad"])

    Ux, j_eq = mean_max_neg_div_equator(
        ds, t0=args.t_window_lo, t1=args.t_window_hi
    )

    if args.h_pert_mode == "ext_heating":
        H = float(args.ext_amp / tau_rad)
        H_note = f"amp/tau_rad = {args.ext_amp}/{tau_rad}"
    else:
        H, _ = mean_max_neg_h_equator(
            ds, t0=args.t_window_lo, t1=args.t_window_hi
        )
        H_note = "mean max(-h) on equator"

    H_bar = float(args.h_bar)
    sigma = args.sigma
    dX = sigma / np.pi

    if H <= 0 or not np.isfinite(H_bar) or Ux <= 0:
        raise SystemExit(f"Bad scalars: H_bar={H_bar}, H={H}, Ux={Ux}")

    k1 = H_bar * Ux / H
    k2 = Ux
    V_steady = k1 * k2 * dX / (k1 + k2) if (k1 + k2) != 0 else float("nan")
    delta_ss = k2 * dX / (k1 + k2) if (k1 + k2) != 0 else float("nan")

    xp_raw = ds["center_h_x"].values.astype(float)
    xc_raw = ds["center_C_x"].values.astype(float)
    xp_u = unwrap_periodic(xp_raw, Lx)
    xc_u = unwrap_periodic(xc_raw, Lx)

    i_ic = int(np.argmin(np.abs(t - args.t_ic)))
    t_ic = float(t[i_ic])
    Xp0 = float(xp_u[i_ic])
    Xc0 = float(xc_u[i_ic])

    def rhs(_tt: float, y: np.ndarray) -> np.ndarray:
        Xp, Xc = float(y[0]), float(y[1])
        return np.array(
            [k1 * (Xc - Xp), k2 * (Xp + dX - Xc)],
            dtype=float,
        )

    dt_int = 0.02
    t_out = t[t >= t_ic]
    y_path = np.zeros((len(t_out), 2), dtype=float)
    y = np.array([Xp0, Xc0], dtype=float)
    cur_t = t_ic
    y_path[0] = y
    for k in range(1, len(t_out)):
        target = float(t_out[k])
        while cur_t + dt_int < target - 1e-9:
            y, cur_t = rk4_step(rhs, y, cur_t, dt_int)
        rem = target - cur_t
        if rem > 1e-12:
            y, cur_t = rk4_step(rhs, y, cur_t, rem)
        y_path[k] = y

    xp_lin = Xp0 + V_steady * (t_out - t_ic)
    xc_steady_from_xp = xp_lin + delta_ss

    fig_dir = args.figure_dir
    if fig_dir is None:
        base_name = os.path.splitext(os.path.basename(args.nc))[0]
        fig_dir = os.path.join(_ROOT, "figures", base_name)
    os.makedirs(fig_dir, exist_ok=True)
    base = os.path.join(fig_dir, "theory_k_from_fields_track")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, xp_u, "b-", lw=1.2, alpha=0.7, label=r"$X_P$ sim (stored $-h$)")
    ax.plot(t, xc_u, "g-", lw=1.2, alpha=0.7, label=r"$X_C$ sim (stored $C$)")
    ax.plot(
        t_out,
        y_path[:, 0],
        "b--",
        lw=2,
        label=r"$X_P$ ODE (theory $k_1,k_2,\Delta X$)",
    )
    ax.plot(t_out, y_path[:, 1], "g--", lw=2, label=r"$X_C$ ODE")
    ax.plot(
        t_out,
        xp_lin,
        "c:",
        lw=1.8,
        label=rf"$X_P$ linear $X_0+V(t-t_{{\rm ic}})$, $V={V_steady:.3f}$",
    )
    ax.plot(
        t_out,
        xc_steady_from_xp,
        color="orange",
        ls=":",
        lw=1.8,
        label=rf"$X_C$ linear $X_P+\delta_\infty$, $\delta_\infty={delta_ss:.3f}$",
    )
    ax.axvline(args.t_ic, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel(r"time $t$ ($T_0$)")
    ax.set_ylabel(r"$x$ ($L_d$)")
    mode_lbl = "H_bar=1, H=amp/τ_rad" if args.h_pert_mode == "ext_heating" else "empirical H"
    ax.set_title(
        rf"{mode_lbl}: $k_1={k1:.3f}$, $k_2={k2:.3f}$, $\Delta X={dX:.3f}$, "
        rf"$V={V_steady:.3f}$"
    )
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(base + ".png", dpi=160)
    plt.close(fig)

    summary_path = base + "_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"nc = {args.nc}\n")
        f.write(f"H_pert mode = {args.h_pert_mode} ({H_note})\n")
        f.write(
            f"window t in [{args.t_window_lo}, {args.t_window_hi}] for U_x"
            + (" and H\n" if args.h_pert_mode == "equator_max" else "\n")
        )
        f.write(f"t_ic = {args.t_ic}, j_eq = {j_eq}, y[j_eq] = {float(ds['y'].values[j_eq]):.6g}\n")
        f.write(f"sigma (L) = {sigma}, Delta X = L/pi = {dX:.8g}\n\n")
        f.write("Scalars:\n")
        f.write(f"  H_bar = {H_bar:.8g}\n")
        f.write(f"  H     = {H:.8g}  ({H_note})\n")
        f.write(f"  U_x   = mean max(-div u) on equator = {Ux:.8g}\n\n")
        f.write("Theory:\n")
        f.write(f"  k1 = H_bar * U_x / H = {k1:.8g}\n")
        f.write(f"  k2 = U_x = {k2:.8g}\n")
        f.write(f"  V_steady = k1 k2 DeltaX / (k1+k2) = {V_steady:.8g}\n")
        f.write(f"  delta_ss = k2 DeltaX / (k1+k2) = {delta_ss:.8g}\n")
        f.write(f"  X_P(t_ic) = {Xp0:.8g}, X_C(t_ic) = {Xc0:.8g}\n")
        f.write(f"\nWrote {base}.png\n")

    print(open(summary_path, encoding="utf-8").read())


if __name__ == "__main__":  # pragma: no cover
    main()
