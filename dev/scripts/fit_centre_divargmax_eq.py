#!/usr/bin/env python3
"""Refit the two-centre Vallis ODE using argmax-of-divergence centres on
the equator.

Centre definitions (per time step, on the y = 0 row):
    X_P = argmax_x ( -div(u, v) | y=0 )           -- mass-flux convergence
    X_C = argmax_x ( -div(u q, v q) | y=0 )       -- moisture-flux convergence

Both fits are produced for direct comparison with the previous run-pair
(fit_centre_steady_simple.py, fit_centre_ode_exp3.py):

    [steady]      X_P(t) = X0_P + V t,   X_C(t) = X0_C + V t,
                  delta = X0_C - X0_P,   k1 = V / delta
    [ODE]         dX_P/dt = k1 (X_C - X_P),
                  dX_C/dt = k2 (X_P + DeltaX - X_C)

Outputs (figures/<case>/divargmax_eq_*.png + .txt) are labelled clearly.

Default case is the long moist-Gill run we've been working with:
    output/exp3_long_R5_maxsmooth_sigma1_gamma0p8_r0p05.nc
"""
from __future__ import annotations

import argparse
import os
import sys

_MPLCONFIGDIR = os.path.join("/tmp", f"matplotlib-{os.getuid()}")
os.makedirs(_MPLCONFIGDIR, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", _MPLCONFIGDIR)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Reuse the well-tested ODE-fit helpers (lag equation, two-equation fit).
from scripts.fit_centre_ode_exp3 import (  # noqa: E402
    central_diff,
    fill_nan_linear_1d,
    fit_lag_equation,
    fit_steady_state,
    fit_two_equations,
    unwrap_periodic,
    _r2_from_resid,
)
from betaplane_swe.grid import divergence  # noqa: E402


# ---------------------------------------------------------------------------
# Centre tracks
# ---------------------------------------------------------------------------
def compute_argmax_centres(ds: xr.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """X_P, X_C = argmax of -div(u) and -div(uq) on the y = 0 row."""
    Lx = float(ds.attrs["Lx"])
    dx = float(ds.attrs["dx"])
    dy = float(ds.attrs["dy"])
    x = ds["x"].values.astype(float)
    y = ds["y"].values.astype(float)
    j_eq = int(np.argmin(np.abs(y)))

    nt = ds.sizes["time"]
    xp = np.full(nt, np.nan)
    xc = np.full(nt, np.nan)
    for i in range(nt):
        u = ds["u"].isel(time=i).values
        v = ds["v"].isel(time=i).values
        q = ds["q"].isel(time=i).values
        ndu = -divergence(u, v, dx, dy)
        nduq = -divergence(u * q, v * q, dx, dy)
        xp[i] = float(x[int(np.argmax(ndu[j_eq, :]))])
        xc[i] = float(x[int(np.argmax(nduq[j_eq, :]))])

    return (
        unwrap_periodic(fill_nan_linear_1d(xp), Lx),
        unwrap_periodic(fill_nan_linear_1d(xc), Lx),
    )


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
LABEL_XP = r"$X_P=\arg\max_x(-\nabla\!\cdot u)|_{y=0}$"
LABEL_XC = r"$X_C=\arg\max_x(-\nabla\!\cdot(uq))|_{y=0}$"


def plot_steady(out_path, times, xp, xc, steady, case):
    fig, axes = plt.subplots(
        2, 1, figsize=(9.0, 6.5),
        gridspec_kw={"height_ratios": [2.0, 1.0]},
        sharex=True, constrained_layout=True,
    )
    ax = axes[0]
    m = np.isfinite(xp) & np.isfinite(xc)
    ax.plot(times[m], xp[m], color="C3", lw=1.6, label=LABEL_XP)
    ax.plot(times[m], xc[m], color="C4", lw=1.6, label=LABEL_XC)
    t = steady["t"]
    V = steady["V"]
    X0_P = steady["X0_P"]
    X0_C = steady["X0_C"]
    ax.plot(t, X0_P + V * t, "--", color="C3", lw=1.4,
            label=rf"steady: $X_P = {X0_P:.3f}+{V:.4f}\,t$")
    ax.plot(t, X0_C + V * t, "--", color="C4", lw=1.4,
            label=rf"steady: $X_C = {X0_C:.3f}+{V:.4f}\,t$")
    ax.axvspan(t[0], t[-1], color="0.5", alpha=0.12, label="fit window")
    ax.set_ylabel(r"$x$ position [$L_d$, unwrapped]")
    ax.set_title(
        f"{case} — steady fit (argmax-on-equator centres)\n"
        rf"$V={V:.4f}$  $\delta=\langle X_C - X_P\rangle={steady['delta_mean']:+.3f}\pm{steady['delta_std']:.3f}$  "
        rf"$k_1=V/\delta={steady['k1']:+.4f}$  $R^2={steady['r2']:.4f}$"
    )
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)

    axb = axes[1]
    delta = xc - xp
    axb.plot(times, delta, color="purple", lw=1.0, label=r"$X_C-X_P$")
    axb.axhline(steady["delta_mean"], color="k", ls="--", lw=1.0,
                label=rf"$\langle\delta\rangle={steady['delta_mean']:+.3f}$")
    axb.axhline(0.0, color="0.4", lw=0.5)
    axb.axvspan(t[0], t[-1], color="0.5", alpha=0.12)
    axb.set_xlabel(r"$t$ [$T_0$]")
    axb.set_ylabel(r"$X_C-X_P$ [$L_d$]")
    axb.legend(loc="best", fontsize=8)
    axb.grid(alpha=0.3)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_lag_scatter(out_path, lag, case):
    fig, ax = plt.subplots(figsize=(6.5, 5), constrained_layout=True)
    Z, Y = lag["Z"], lag["Y"]
    inl = lag["inlier"]
    ax.scatter(Z[~inl], Y[~inl], s=14, alpha=0.35, c="gray", label="rejected")
    ax.scatter(Z[inl], Y[inl], s=22, alpha=0.8, c="C2", label="inliers")
    zz = np.linspace(np.nanmin(Z), np.nanmax(Z), 50)
    a, slope, b = lag["intercept"], lag["slope"], lag["b"]
    ax.plot(zz, slope * zz + a, "r-", lw=2,
            label=rf"$\dot\delta = {a:+.4f} - {b:+.4f}\,\delta$")
    ax.axhline(0.0, color="k", lw=0.5, alpha=0.5)
    ax.axvline(0.0, color="k", lw=0.5, alpha=0.5)
    ax.set_xlabel(r"$\delta = X_C - X_P$ [$L_d$]")
    ax.set_ylabel(r"$\dot\delta$  [$L_d/T_0$]")
    ax.set_title(
        f"{case} — lag-equation fit (argmax-on-equator centres)\n"
        rf"$\dot\delta=a-b\delta$    "
        rf"MSE={lag['mse_lag']:.2e}   ({lag['n_inlier']}/{lag['nfit']} pts)"
    )
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_two_eq_scatter(out_path, two, case):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), constrained_layout=True)
    Zp, Yp = two["Zp"], two["Yp"]
    Zc, Yc = two["Zc"], two["Yc"]
    inl1, inl2 = two["inl1"], two["inl2"]
    k1, k2, a = two["k1"], two["k2"], two["a"]

    axes[0].scatter(Zp[~inl1], Yp[~inl1], s=14, alpha=0.35, c="gray")
    axes[0].scatter(Zp[inl1], Yp[inl1], s=20, alpha=0.8, c="C0", label="inliers")
    zz = np.linspace(np.nanmin(Zp), np.nanmax(Zp), 50)
    axes[0].plot(zz, k1 * zz, "r-", lw=2, label=rf"$\dot X_P=k_1(X_C-X_P)$, $k_1={k1:+.4f}$")
    axes[0].set_xlabel(r"$X_C-X_P$ [$L_d$]")
    axes[0].set_ylabel(r"$\dot X_P$ [$L_d/T_0$]")
    axes[0].set_title(rf"$\dot X_P$ regression   MSE={two['mse_p']:.2e}")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].scatter(Zc[~inl2], Yc[~inl2], s=14, alpha=0.35, c="gray")
    axes[1].scatter(Zc[inl2], Yc[inl2], s=20, alpha=0.8, c="C1", label="inliers")
    zz = np.linspace(np.nanmin(Zc), np.nanmax(Zc), 50)
    axes[1].plot(zz, k2 * zz + a, "r-", lw=2,
                 label=rf"$\dot X_C=k_2(X_P-X_C)+k_2\Delta X$, $k_2={k2:+.4f}$, $a={a:+.4f}$")
    axes[1].set_xlabel(r"$X_P-X_C$ [$L_d$]")
    axes[1].set_ylabel(r"$\dot X_C$ [$L_d/T_0$]")
    axes[1].set_title(rf"$\dot X_C$ regression   MSE={two['mse_c']:.2e}")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle(f"{case} — two-equation regressions (argmax-on-equator centres)",
                 fontsize=10)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pde_vs_ode(out_path, times, xp, xc, t_ode, xp_ode, xc_ode,
                    tlo, thi, case, k1, k2, dX, V_pred,
                    mse_p, mse_c, mse_lag):
    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    m = np.isfinite(xp) & np.isfinite(xc)
    ax.plot(times[m], xp[m], color="C3", lw=1.8, label=f"PDE: {LABEL_XP}")
    ax.plot(times[m], xc[m], color="C4", lw=1.8, label=f"PDE: {LABEL_XC}")
    ax.plot(t_ode, xp_ode, "--", color="C3", lw=1.2, alpha=0.85,
            label=r"ODE $X_P$")
    ax.plot(t_ode, xc_ode, "--", color="C4", lw=1.2, alpha=0.85,
            label=r"ODE $X_C$")
    ax.axvspan(tlo, thi, color="0.5", alpha=0.12, label="fit window")
    ax.set_xlabel(r"$t$ [$T_0$]")
    ax.set_ylabel(r"$x$ position [$L_d$, unwrapped]")
    ax.set_title(
        f"{case} — ODE vs PDE (argmax-on-equator centres)\n"
        rf"$k_1={k1:+.4f}$, $k_2={k2:+.4f}$, $\Delta X={dX:+.4f}$, "
        rf"$V_{{\rm pred}}={V_pred:+.4f}$ | "
        rf"MSE: $\dot X_P$={mse_p:.2e}, $\dot X_C$={mse_c:.2e}, $\dot\delta$={mse_lag:.2e}"
    )
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--nc",
        default=os.path.join(
            ROOT, "output",
            "exp3_long_R5_maxsmooth_sigma1_gamma0p8_r0p05.nc",
        ),
    )
    p.add_argument("--tlo", type=float, default=40.0)
    p.add_argument("--thi", type=float, default=110.0)
    p.add_argument("--outlier-thresh", type=float, default=3.0)
    p.add_argument("--outlier-maxiter", type=int, default=8)
    p.add_argument("--no-outliers", action="store_true")
    p.add_argument("--outdir", default=None)
    p.add_argument("--prefix", default="divargmax_eq")
    args = p.parse_args()

    nc_path = os.path.abspath(args.nc)
    stem = os.path.splitext(os.path.basename(nc_path))[0]
    outdir = args.outdir or os.path.join(ROOT, "figures", stem)
    os.makedirs(outdir, exist_ok=True)
    case = stem
    short_case = "Moist Gill (γ=0.8, r=0.05, σ=1)" \
        if "sigma1_gamma0p8_r0p05" in stem else stem
    pre = args.prefix

    print(f"=== {case}  (argmax-on-equator centres) ===")
    with xr.open_dataset(nc_path) as ds:
        times = ds["time"].values.astype(float)
        xp, xc = compute_argmax_centres(ds)

    print(f"  fit window: {args.tlo:g} < t < {args.thi:g}")
    print(f"  X_P = argmax_x (-div u)   on y=0")
    print(f"  X_C = argmax_x (-div(uq)) on y=0")

    steady = fit_steady_state(times, xp, xc, tlo=args.tlo, thi=args.thi)
    lag = fit_lag_equation(
        times, xp, xc, tlo=args.tlo, thi=args.thi,
        no_outliers=args.no_outliers,
        thresh=args.outlier_thresh, max_iter=args.outlier_maxiter,
    )
    two = fit_two_equations(
        times, xp, xc, tlo=args.tlo, thi=args.thi,
        no_outliers=args.no_outliers,
        thresh=args.outlier_thresh, max_iter=args.outlier_maxiter,
    )
    R2_lag = _r2_from_resid(
        lag["Y"][lag["inlier"]],
        lag["slope"] * lag["Z"][lag["inlier"]] + lag["intercept"],
    )

    print()
    print("[STEADY FIT]  X_P = X0_P + V t,  X_C = X0_C + V t")
    if steady is None:
        print("  insufficient data in window")
    else:
        print(f"  V              = {steady['V']:+.6f}")
        print(f"  X0_P, X0_C     = {steady['X0_P']:+.4f}, {steady['X0_C']:+.4f}")
        print(f"  delta_extrap   = {steady['delta_extrap']:+.6f}")
        print(f"  delta_mean     = {steady['delta_mean']:+.6f}  "
              f"(std {steady['delta_std']:.4g})")
        print(f"  k1 = V/delta   = {steady['k1']:+.6f}")
        print(f"  R^2_steady     = {steady['r2']:.6f}")
        print(f"  rms residuals  = X_P {steady['rms_p']:.3g}, X_C {steady['rms_c']:.3g}")

    print()
    print("[LAG EQUATION]   d(delta)/dt = a - b * delta")
    print(f"  b = k1+k2      = {lag['b']:+.6f}")
    print(f"  a = k2 * dX    = {lag['intercept']:+.6f}")
    if abs(lag["b"]) > 1e-12:
        print(f"  steady delta   = a/b = {lag['intercept']/lag['b']:+.6f}")
    print(f"  MSE_lag        = {lag['mse_lag']:.4e}    R^2 = {R2_lag:.6f}")
    print(f"  inliers        = {lag['n_inlier']}/{lag['nfit']}")

    print()
    print("[TWO-EQUATION FIT]")
    print(f"  k1 = {two['k1']:+.6f}    MSE(dXp) = {two['mse_p']:.4e}")
    print(f"  k2 = {two['k2']:+.6f}    a = {two['a']:+.6f}    MSE(dXc) = {two['mse_c']:.4e}")
    print(f"  Delta X        = {two['dX']:+.6f}")
    print(f"  V_pred         = k1 k2/(k1+k2) * Delta X = {two['V_pred']:+.6f}")

    # Plots
    if steady is not None:
        f_steady = os.path.join(outdir, f"{pre}_steady_fit.png")
        plot_steady(f_steady, times, xp, xc, steady, short_case)
        print(f"wrote {f_steady}")

    f_lag = os.path.join(outdir, f"{pre}_lag_scatter.png")
    plot_lag_scatter(f_lag, lag, short_case)
    print(f"wrote {f_lag}")

    f_two = os.path.join(outdir, f"{pre}_two_eq_scatter.png")
    plot_two_eq_scatter(f_two, two, short_case)
    print(f"wrote {f_two}")

    # ODE integration with the two-equation fit constants.
    try:
        from scipy.integrate import solve_ivp  # type: ignore
    except ImportError as exc:
        raise SystemExit("scipy required for ODE integration") from exc

    t0 = args.tlo
    t1 = min(float(times[-1]), args.thi + 50.0)
    dt_out = float(times[1] - times[0])
    i0 = int(np.argmin(np.abs(times - t0)))
    y0 = np.array([xp[i0], xc[i0]], dtype=float)
    k1, k2, dX = two["k1"], two["k2"], two["dX"]

    def ode_rhs(_t, y):
        a, b = y
        return np.array([k1 * (b - a), k2 * (a + dX - b)], dtype=float)

    sol = solve_ivp(
        ode_rhs, (t0, t1), y0,
        t_eval=np.arange(t0, t1 + 0.25 * dt_out, dt_out),
        method="RK45", rtol=1e-6, atol=1e-8,
    )
    if not sol.success:
        print("solve_ivp failed:", sol.message)

    f_pde_ode = os.path.join(outdir, f"{pre}_ode_vs_pde.png")
    plot_pde_vs_ode(
        f_pde_ode, times, xp, xc,
        sol.t, sol.y[0], sol.y[1],
        args.tlo, args.thi, short_case,
        k1, k2, dX, two["V_pred"],
        two["mse_p"], two["mse_c"], lag["mse_lag"],
    )
    print(f"wrote {f_pde_ode}")

    # Text summary
    summary_path = os.path.join(outdir, f"{pre}_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"centre ODE/steady fit ({case})\n")
        f.write("centres: X_P = argmax_x(-div u)|_eq, "
                "X_C = argmax_x(-div(uq))|_eq\n")
        f.write(f"window {args.tlo} < t < {args.thi}\n")
        f.write(f"outlier rejection = {'off' if args.no_outliers else 'on'}\n")
        if steady is not None:
            f.write("\n[steady fit]\n")
            f.write(f"  V              = {steady['V']:.6g}\n")
            f.write(f"  X0_P, X0_C     = {steady['X0_P']:.6g}, {steady['X0_C']:.6g}\n")
            f.write(f"  delta_extrap   = {steady['delta_extrap']:.6g}\n")
            f.write(f"  delta_mean     = {steady['delta_mean']:.6g} "
                    f"(std {steady['delta_std']:.6g})\n")
            f.write(f"  k1 = V/delta   = {steady['k1']:.6g}\n")
            f.write(f"  R^2_steady     = {steady['r2']:.6g}\n")
            f.write(f"  rms residuals  = X_P {steady['rms_p']:.6g}, "
                    f"X_C {steady['rms_c']:.6g}\n")
        f.write("\n[lag equation]\n")
        f.write(f"  b = k1+k2      = {lag['b']:.6g}\n")
        f.write(f"  a = k2 dX      = {lag['intercept']:.6g}\n")
        f.write(f"  MSE_lag        = {lag['mse_lag']:.6g}\n")
        f.write(f"  R^2_lag        = {R2_lag:.6g}\n")
        f.write(f"  inliers        = {lag['n_inlier']}/{lag['nfit']}\n")
        f.write("\n[two-equation fit]\n")
        f.write(f"  k1 = {two['k1']:.6g}\n")
        f.write(f"  k2 = {two['k2']:.6g}\n")
        f.write(f"  a  = {two['a']:.6g}\n")
        f.write(f"  Delta X = {two['dX']:.6g}\n")
        f.write(f"  V_pred = {two['V_pred']:.6g}\n")
    print(f"wrote {summary_path}")


if __name__ == "__main__":
    main()
