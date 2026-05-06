"""Run a single mitigation experiment for the exp3 asymmetric blow-up.

Usage:
    python run_one.py LABEL [k=v ...]

Recognised k=v overrides:
    lock_yc=true|false
    q_floor=true|false
    nu_q=<float>
    tracker=centroid|max_smooth
    band_y=<float>
    sigma=<float>          (Gaussian-filter sigma, in grid points)
    T_end=<float>
"""
from __future__ import annotations

import os
import sys
import time

REPO = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe"
sys.path.insert(0, REPO)

import numpy as np
import xarray as xr

from betaplane_swe.experiments.exp3_moving_heating import make_config
from betaplane_swe import run_case as rc


def parse_bool(s: str) -> bool:
    return s.lower() in ("1", "true", "t", "yes", "y", "on")


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        raise SystemExit(__doc__)
    label = argv[1]

    overrides = {}
    for tok in argv[2:]:
        if "=" not in tok:
            raise SystemExit(f"bad override (expect k=v): {tok!r}")
        k, v = tok.split("=", 1)
        overrides[k] = v

    cfg = make_config(name=label, T_end=float(overrides.get("T_end", 160.0)))
    cfg.physics.tau_c = 1.0
    cfg.physics.gamma = 0.8
    cfg.moving_heater.Cmag = 2.0

    cfg.moving_heater.lock_yc = parse_bool(overrides.get("lock_yc", "false"))
    cfg.moving_heater.tracker = overrides.get("tracker", "centroid")  # type: ignore[assignment]
    cfg.moving_heater.search_band_y = float(overrides.get("band_y", 2.0))
    cfg.moving_heater.smooth_sigma = float(overrides.get("sigma", 1.0))
    cfg.numerics.q_floor = parse_bool(overrides.get("q_floor", "false"))
    cfg.numerics.nu_q = float(overrides.get("nu_q", 0.0))

    cfg.save_figures = False
    cfg.output_every = 5.0

    print(
        f"[{label}] tau_c={cfg.physics.tau_c}  gamma={cfg.physics.gamma}  "
        f"Cmag={cfg.moving_heater.Cmag}  T_end={cfg.T_end}",
        flush=True,
    )
    print(
        f"[{label}] lock_yc={cfg.moving_heater.lock_yc}  "
        f"q_floor={cfg.numerics.q_floor}  nu_q={cfg.numerics.nu_q}  "
        f"tracker={cfg.moving_heater.tracker}  band_y={cfg.moving_heater.search_band_y}  "
        f"sigma={cfg.moving_heater.smooth_sigma}",
        flush=True,
    )

    t0 = time.time()
    res = rc.run(cfg)
    print(f"[{label}] elapsed {time.time() - t0:.1f} s  ->  {res.nc_path}", flush=True)

    # Quick post-run summary so the slurm log alone tells us if it stayed stable.
    ds = xr.open_dataset(res.nc_path)
    y = ds.y.values
    h_all = ds.h.values
    q_all = ds.q.values
    QL_end = ds.Q_L.values[-1]
    if np.abs(QL_end).max() > 1e-12:
        yc = float((np.abs(QL_end).sum(axis=1) * y).sum() / np.abs(QL_end).sum())
    else:
        yc = float("nan")
    asym_h_end = float(np.abs(0.5 * (h_all[-1] - h_all[-1][::-1])).max())
    print(
        f"[{label}] SUMMARY  max|h|_ever={float(np.abs(h_all).max()):.3e}  "
        f"max|h|_end={float(np.abs(h_all[-1]).max()):.3e}  "
        f"asym_h_end={asym_h_end:.3e}  yc(QL)_end={yc:+.4f}  "
        f"min(q)={float(q_all.min()):.3e}  max(q)={float(q_all.max()):.3e}",
        flush=True,
    )
    ds.close()


if __name__ == "__main__":
    main(sys.argv)
