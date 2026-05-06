#!/usr/bin/env python3
"""Analyze the R5 parameter sweep after the Slurm jobs finish.

For each NetCDF in the manifest (plus optional exp3 long baselines):
  * estimate propagation speed from the minimal steady fit
        X_P = X0 + c t
        X_C = X0 + c t + delta
    with X_P = centroid of max(-div u, 0), X_C = centroid of C.
  * average max_x(-div u) on the equator over the same time window.
  * plot speed against sigma, gamma, r_m, and mean(max(-div u))*sigma/pi.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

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

from betaplane_swe.grid import divergence  # noqa: E402


def periodic_centroid_x(x: np.ndarray, weights_x: np.ndarray, Lx: float) -> float:
    w = np.maximum(np.asarray(weights_x, dtype=float), 0.0)
    sw = float(np.sum(w))
    if sw <= 1e-30 or not np.isfinite(sw):
        return float("nan")
    theta = 2.0 * np.pi * x / Lx
    s = float(np.sum(w * np.sin(theta)))
    c = float(np.sum(w * np.cos(theta)))
    if s == 0.0 and c == 0.0:
        return float("nan")
    phi = np.arctan2(s, c)
    if phi < 0.0:
        phi += 2.0 * np.pi
    return phi * Lx / (2.0 * np.pi)


def unwrap_periodic(track: np.ndarray, Lx: float) -> np.ndarray:
    out = np.asarray(track, dtype=float).copy()
    for i in range(1, out.size):
        if not np.isfinite(out[i]) or not np.isfinite(out[i - 1]):
            continue
        step = out[i] - out[i - 1]
        step = (step + 0.5 * Lx) % Lx - 0.5 * Lx
        out[i] = out[i - 1] + step
    return out


def fit_steady(
    times: np.ndarray,
    xp: np.ndarray,
    xc: np.ndarray,
    *,
    tlo: float,
    thi: float,
) -> dict[str, float]:
    mask = (times >= tlo) & (times <= thi) & np.isfinite(xp) & np.isfinite(xc)
    t = times[mask]
    xpw = xp[mask]
    xcw = xc[mask]
    n = int(t.size)
    if n < 3:
        raise ValueError("not enough valid samples in fit window")

    A = np.zeros((2 * n, 3), dtype=float)
    A[:n, 0] = 1.0
    A[:n, 1] = t
    A[n:, 0] = 1.0
    A[n:, 1] = t
    A[n:, 2] = 1.0
    rhs = np.concatenate([xpw, xcw])
    X0, speed, delta = np.linalg.lstsq(A, rhs, rcond=None)[0]

    pred_p = X0 + speed * t
    pred_c = X0 + speed * t + delta
    res_p = xpw - pred_p
    res_c = xcw - pred_c
    ss_res = float(np.sum(res_p**2) + np.sum(res_c**2))
    ss_tot = float(np.sum((rhs - np.mean(rhs)) ** 2))
    return {
        "X0": float(X0),
        "speed": float(speed),
        "delta": float(delta),
        "k1": float(speed / delta) if abs(delta) > 1e-12 else float("nan"),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan"),
        "rms_p": float(np.sqrt(np.mean(res_p**2))),
        "rms_c": float(np.sqrt(np.mean(res_c**2))),
        "n_fit": float(n),
    }


def compute_case_metrics(
    nc_path: str,
    *,
    sigma_y: float,
    tlo: float,
    thi: float,
) -> tuple[dict[str, float], float]:
    with xr.open_dataset(nc_path) as ds:
        Lx = float(ds.attrs["Lx"])
        dx = float(ds.attrs["dx"])
        dy = float(ds.attrs["dy"])
        x = ds["x"].values.astype(float)
        y = ds["y"].values.astype(float)
        times = ds["time"].values.astype(float)
        j_eq = int(np.argmin(np.abs(y)))

        wy = np.exp(-0.5 * (y / max(sigma_y, 1e-12)) ** 2)
        wy /= float(np.sum(wy))

        nt = times.size
        xp = np.full(nt, np.nan)
        xc = np.full(nt, np.nan)
        max_neg_div_eq = np.full(nt, np.nan)
        for i in range(nt):
            u = ds["u"].isel(time=i).values
            v = ds["v"].isel(time=i).values
            C = ds["C"].isel(time=i).values
            div = divergence(u, v, dx, dy)
            conv = np.maximum(-div, 0.0)
            xp[i] = periodic_centroid_x(x, np.sum(conv * wy[:, None], axis=0), Lx)
            xc[i] = periodic_centroid_x(x, np.sum(C * wy[:, None], axis=0), Lx)
            max_neg_div_eq[i] = float(np.max(-div[j_eq, :]))

        xp = unwrap_periodic(xp, Lx)
        xc = unwrap_periodic(xc, Lx)
        fit = fit_steady(times, xp, xc, tlo=tlo, thi=thi)
        avg_mask = (times >= tlo) & (times <= thi) & np.isfinite(max_neg_div_eq)
        mean_max_neg_div_eq = float(np.mean(max_neg_div_eq[avg_mask]))

    return fit, mean_max_neg_div_eq


# Long R5 runs: same physics (gamma=0.8, r_m=0.1, Cmag=2, …) except heater sx=sy=sigma.
# Standard `name` keys for CSV/plots; `nc` is the on-disk experiment output.
EXP3_LONG_BASELINE_SIGMA: tuple[tuple[str, str, str], ...] = (
    ("0.5", "exp3_long_R5_sigma0.5", "output/exp3_long_R5_maxsmooth_sigma0.5.nc"),
    ("1.0", "exp3_long_R5_sigma1", "output/exp3_long_R5_maxsmooth_sigma1.nc"),
    ("1.5", "exp3_long_R5_sigma1.5", "output/exp3_long_R5_maxsmooth.nc"),
)

EXP3_LONG_BASELINE_NAMES = frozenset(name for _, name, _ in EXP3_LONG_BASELINE_SIGMA)


def read_manifest(path: str, include_existing: bool) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            rows.extend(dict(r) for r in csv.DictReader(f))

    if include_existing:
        # Prepend newest first so after three inserts order is 0.5, 1, 1.5.
        for sigma_str, name, rel_nc in reversed(EXP3_LONG_BASELINE_SIGMA):
            abs_nc = os.path.join(ROOT, rel_nc)
            if os.path.isfile(abs_nc):
                rows.insert(
                    0,
                    {
                        "name": name,
                        "kind": "sigma",
                        "sigma": sigma_str,
                        "gamma": "0.8",
                        "r_m": "0.10",
                        "nc": rel_nc,
                    },
                )

    seen: set[tuple[str, str]] = set()
    unique: list[dict[str, str]] = []
    for row in rows:
        key = (row.get("name", ""), row.get("nc", ""))
        if key in seen:
            continue
        seen.add(key)
        unique.append(row)
    return unique


def as_float(row: dict[str, str], key: str, default: float = float("nan")) -> float:
    try:
        return float(row.get(key, ""))
    except (TypeError, ValueError):
        return default


def analyze_rows(args: argparse.Namespace) -> tuple[list[dict[str, object]], list[str]]:
    rows = read_manifest(args.manifest, include_existing=not args.no_existing)
    results: list[dict[str, object]] = []
    missing: list[str] = []

    for row in rows:
        name = row.get("name", "")
        nc = row.get("nc", "")
        nc_path = nc if os.path.isabs(nc) else os.path.join(ROOT, nc)
        sigma = as_float(row, "sigma")
        gamma = as_float(row, "gamma")
        r_m = as_float(row, "r_m")

        base = {
            "name": name,
            "kind": row.get("kind", ""),
            "sigma": sigma,
            "gamma": gamma,
            "r_m": r_m,
            "nc": nc_path,
        }
        if not os.path.exists(nc_path):
            missing.append(f"{name}: missing {nc_path}")
            results.append({**base, "status": "missing"})
            continue

        try:
            fit, mean_div = compute_case_metrics(
                nc_path,
                sigma_y=args.sigma_y,
                tlo=args.tlo,
                thi=args.thi,
            )
        except Exception as exc:
            missing.append(f"{name}: failed ({exc})")
            results.append({**base, "status": "failed", "error": str(exc)})
            continue

        scaled = mean_div * sigma / np.pi if np.isfinite(sigma) else float("nan")
        results.append(
            {
                **base,
                "status": "ok",
                "speed": fit["speed"],
                "delta": fit["delta"],
                "k1": fit["k1"],
                "r2": fit["r2"],
                "rms_p": fit["rms_p"],
                "rms_c": fit["rms_c"],
                "n_fit": fit["n_fit"],
                "mean_max_neg_div_eq": mean_div,
                "mean_max_neg_div_eq_sigma_over_pi": scaled,
            }
        )
        print(
            f"{name}: speed={fit['speed']:.5f} sigma={sigma:g} "
            f"gamma={gamma:g} r_m={r_m:g} "
            f"<max(-div)>*sigma/pi={scaled:.5f}",
            flush=True,
        )

    return results, missing


def write_results_csv(path: str, rows: list[dict[str, object]]) -> None:
    fields = [
        "status",
        "name",
        "kind",
        "sigma",
        "gamma",
        "r_m",
        "speed",
        "delta",
        "k1",
        "r2",
        "rms_p",
        "rms_c",
        "n_fit",
        "mean_max_neg_div_eq",
        "mean_max_neg_div_eq_sigma_over_pi",
        "nc",
        "error",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})


def ok_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    return [r for r in rows if r.get("status") == "ok"]


def f(row: dict[str, object], key: str) -> float:
    try:
        return float(row[key])
    except Exception:
        return float("nan")


def plot_speed_vs_sigma(rows: list[dict[str, object]], outdir: str) -> None:
    data = [
        r
        for r in ok_rows(rows)
        if abs(f(r, "gamma") - 0.8) < 1e-9 and abs(f(r, "r_m") - 0.10) < 1e-9
    ]
    if not data:
        return
    # The "manifest sweep" and the exp3 long sigma trio are the same
    # experiment family (gamma=0.8, r_m=0.1, only sigma varies), so plot
    # them as a single curve in one colour.
    data.sort(key=lambda r: f(r, "sigma"))
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    ax.plot(
        [f(r, "sigma") for r in data],
        [f(r, "speed") for r in data],
        "o-",
        lw=1.6,
        color="C0",
    )
    ax.set_xlabel(r"Heater width $\sigma$ [$L_d$]")
    ax.set_ylabel(r"Propagation speed $c$")
    ax.set_title(r"Speed vs heater width ($\gamma=0.8$, $r_m=0.1$)")
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(outdir, "speed_vs_sigma.png"), dpi=160)
    plt.close(fig)


def plot_speed_vs_gamma(rows: list[dict[str, object]], outdir: str) -> None:
    data = [r for r in ok_rows(rows) if abs(f(r, "sigma") - 1.0) < 1e-9]
    if not data:
        return
    by_drag: dict[float, list[dict[str, object]]] = defaultdict(list)
    for row in data:
        by_drag[f(row, "r_m")].append(row)
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    for drag, group in sorted(by_drag.items()):
        group.sort(key=lambda r: f(r, "gamma"))
        ax.plot(
            [f(r, "gamma") for r in group],
            [f(r, "speed") for r in group],
            "o-",
            lw=1.6,
            label=fr"$r_m={drag:g}$",
        )
    ax.set_xlabel(r"Latent heating strength $\gamma$")
    ax.set_ylabel(r"Propagation speed $c$")
    ax.set_title(r"Speed vs latent heating strength ($\sigma=1$)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(outdir, "speed_vs_gamma.png"), dpi=160)
    plt.close(fig)


def plot_speed_vs_drag(rows: list[dict[str, object]], outdir: str) -> None:
    data = [r for r in ok_rows(rows) if abs(f(r, "sigma") - 1.0) < 1e-9]
    if not data:
        return
    by_gamma: dict[float, list[dict[str, object]]] = defaultdict(list)
    for row in data:
        by_gamma[f(row, "gamma")].append(row)
    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    for gamma, group in sorted(by_gamma.items()):
        group.sort(key=lambda r: f(r, "r_m"))
        ax.plot(
            [f(r, "r_m") for r in group],
            [f(r, "speed") for r in group],
            "o-",
            lw=1.3,
            label=f"gamma={gamma:g}",
        )
    ax.set_xlabel(r"Rayleigh drag $r_m$")
    ax.set_ylabel(r"Propagation speed $c$")
    ax.set_title(r"Speed vs Rayleigh drag ($\sigma=1$)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(outdir, "speed_vs_drag.png"), dpi=160)
    plt.close(fig)


def plot_speed_vs_scaled_div(rows: list[dict[str, object]], outdir: str) -> None:
    data = ok_rows(rows)
    if not data:
        return
    fig, ax = plt.subplots(figsize=(6.7, 5.0), constrained_layout=True)
    sigma_data = [r for r in data if r.get("kind") == "sigma"]
    grid_data = [r for r in data if r.get("kind") != "sigma"]
    # sigma_data lumps the manifest sigma sweep and the exp3 long trio
    # together (same experiment, different sigma values) into one colour.
    if sigma_data:
        ax.scatter(
            [f(r, "mean_max_neg_div_eq_sigma_over_pi") for r in sigma_data],
            [f(r, "speed") for r in sigma_data],
            s=60,
            marker="s",
            color="C0",
            label=r"$\sigma$ sweep ($\gamma=0.8$, $r_m=0.1$)",
        )
    if grid_data:
        ax.scatter(
            [f(r, "mean_max_neg_div_eq_sigma_over_pi") for r in grid_data],
            [f(r, "speed") for r in grid_data],
            s=42,
            color="C1",
            alpha=0.85,
            label=r"$\gamma$/$r_m$ sweep ($\sigma=1$)",
        )

    all_x = np.asarray([f(r, "mean_max_neg_div_eq_sigma_over_pi") for r in data])
    all_y = np.asarray([f(r, "speed") for r in data])
    m = np.isfinite(all_x) & np.isfinite(all_y)
    if m.sum() >= 2:
        slope = float(np.dot(all_x[m], all_y[m]) / np.dot(all_x[m], all_x[m]))
        xx = np.linspace(0.0, float(np.max(all_x[m])) * 1.05, 100)
        ax.plot(xx, slope * xx, "k--", lw=1.0, label=f"fit through 0: {slope:.2f} x")

    ax.set_xlabel(r"$U_x \cdot \delta X$")
    ax.set_ylabel(r"Simulation propagation speed $c$")
    ax.set_title("Simulation propagation speed vs predicted speed")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.savefig(os.path.join(outdir, "speed_vs_max_neg_div_sigma_over_pi.png"), dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        default=os.path.join(ROOT, "jobs", "R5_param_sweep_manifest.csv"),
    )
    parser.add_argument(
        "--outdir",
        default=os.path.join(ROOT, "figures", "R5_param_sweep"),
    )
    parser.add_argument("--tlo", type=float, default=40.0)
    parser.add_argument("--thi", type=float, default=100.0)
    parser.add_argument("--sigma-y", type=float, default=0.3)
    parser.add_argument(
        "--no-existing",
        action="store_true",
        help=(
            "Do not prepend the three exp3 long baselines "
            "(sigma=0.5, 1.0, 1.5; gamma=0.8, r_m=0.1)."
        ),
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    rows, missing = analyze_rows(args)
    csv_path = os.path.join(args.outdir, "R5_param_sweep_results.csv")
    write_results_csv(csv_path, rows)

    if missing:
        missing_path = os.path.join(args.outdir, "R5_param_sweep_missing.txt")
        with open(missing_path, "w", encoding="utf-8") as fobj:
            fobj.write("\n".join(missing) + "\n")
        print(f"missing/failed cases listed in {missing_path}")

    if ok_rows(rows):
        plot_speed_vs_sigma(rows, args.outdir)
        plot_speed_vs_gamma(rows, args.outdir)
        plot_speed_vs_drag(rows, args.outdir)
        plot_speed_vs_scaled_div(rows, args.outdir)

    print(f"wrote {csv_path}")
    print(f"figures: {args.outdir}")


if __name__ == "__main__":
    main()
