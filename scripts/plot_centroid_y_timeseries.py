#!/usr/bin/env python3
"""Plot meridional centroids vs time from saved NetCDF.

Tracks (post-processing, same formulas as ``diagnostics.field_centroid``):
  * y-centroid of the height depression ``-h`` (threshold 0.5, like ``run_case``)
  * y-centroid of positive moisture anomaly ``max(q - q_g, 0)``
  * y-centroid of the applied latent heating ``Q_L`` from first moment
    ``sum(Q_L * y) / sum(Q_L)`` (Q_L < 0 on the heated blob).
"""

from __future__ import annotations

import argparse
from typing import Optional
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from betaplane_swe.diagnostics import field_centroid  # noqa: E402


def y_centroid_QL(Q_L: np.ndarray, y: np.ndarray, x: np.ndarray) -> float:
    """First meridional moment of Q_L (negative on the heating blob)."""
    Y, _ = np.meshgrid(y, x, indexing="ij")
    s = float(np.sum(Q_L))
    if s == 0.0 or not np.isfinite(s):
        return float("nan")
    return float(np.sum(Q_L * Y) / s)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--nc",
        default=os.path.join(_ROOT, "output", "exp3_long_tc1.nc"),
        help="NetCDF from NCLogger.",
    )
    p.add_argument(
        "--out",
        default=os.path.join(
            _ROOT, "figures", "exp3_long_tc1", "debug", "centroid_y_tracks.png"
        ),
        help="Output PNG path.",
    )
    args = p.parse_args()

    ds = xr.open_dataset(args.nc)
    t = np.asarray(ds["time"].values, dtype=float)
    x = np.asarray(ds["x"].values, dtype=float)
    y = np.asarray(ds["y"].values, dtype=float)
    h = np.asarray(ds["h"].values, dtype=float)
    q = np.asarray(ds["q"].values, dtype=float)
    Q_L = np.asarray(ds["Q_L"].values, dtype=float)
    Lx = float(ds.attrs["Lx"])
    q_g = float(ds.attrs["q_g"])
    t_spin = float(ds.attrs.get("T_spinup", -1.0))

    nt = t.size
    y_h = np.full(nt, np.nan)
    y_q = np.full(nt, np.nan)
    y_heat = np.full(nt, np.nan)

    prev_x_h: Optional[float] = None
    for i in range(nt):
        ce = field_centroid(
            -h[i],
            x,
            y,
            threshold_frac=0.5,
            Lx=Lx,
            prev_x=prev_x_h,
        )
        if ce is not None:
            y_h[i] = ce[1]
            prev_x_h = float(ce[0] % Lx)

        q_pos = np.maximum(q[i] - q_g, 0.0)
        ceq = field_centroid(
            q_pos,
            x,
            y,
            threshold_frac=0.2,
            Lx=Lx,
            prev_x=None,
        )
        if ceq is not None:
            y_q[i] = ceq[1]

        y_heat[i] = y_centroid_QL(Q_L[i], y, x)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t, y_h, label=r"$y_c(-h)$  (depression, thresh 0.5)", lw=1.4)
    ax.plot(t, y_q, label=r"$y_c(\max(q-q_g,0))$  (thresh 0.2)", lw=1.4)
    ax.plot(t, y_heat, label=r"$y_c(Q_L)$  from $\sum y Q_L/\sum Q_L$", lw=1.4, ls="--")
    if t_spin >= 0.0:
        ax.axvline(t_spin, color="0.35", ls=":", lw=1.2, label=f"$T_{{\\rm spinup}}={t_spin:g}$")
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel(r"time $t$")
    ax.set_ylabel(r"meridional centroid $y$")
    ax.set_title(os.path.basename(args.nc) + ": meridional centroids")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.35)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
