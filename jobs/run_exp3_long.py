"""Run exp3 long (T_end=200) with one of the symmetry fixes (R1 or R5).

Other physics matches the previous exp3_long sweep:
    tau_c = 1.0, gamma = 0.8, Cmag = 2.0, sigma = 1.5 (default)

Saves all standard run-time figures (state, equatorial slice, Hovmoller,
centre track) and writes the symmetry diagnostics afterward.

Usage:
    python jobs/run_exp3_long.py R1
    python jobs/run_exp3_long.py R5
    python jobs/run_exp3_long.py R5 0.5      # override heater sigma (sx=sy)
    python jobs/run_exp3_long.py R5 name=my_run sigma=1 gamma=0.8 r_m=0.1
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

REPO = "/n/holylfs06/LABS/kuang_lab/Lab/qingqi/MJO/MJO_project/betaplane_swe"
sys.path.insert(0, REPO)

import numpy as np
import xarray as xr

from betaplane_swe.experiments.exp3_moving_heating import make_config
from betaplane_swe import run_case as rc


PRESETS = {
    "R1": dict(
        name="exp3_long_R1_lockyc",
        lock_yc=True,
        tracker="centroid",
        q_floor=False,
        nu_q=0.0,
    ),
    "R5": dict(
        name="exp3_long_R5_maxsmooth",
        lock_yc=False,
        tracker="max_smooth",
        band_y=2.0,
        smooth_sigma=1.0,
        q_floor=False,
        nu_q=0.0,
    ),
}


def parse_bool(value: str) -> bool:
    return value.lower() in ("1", "true", "t", "yes", "y", "on")


def parse_args(argv: list[str]) -> tuple[str, dict[str, str]]:
    if len(argv) < 2 or argv[1] not in PRESETS:
        raise SystemExit(__doc__)

    overrides: dict[str, str] = {}
    legacy_sigma: str | None = None
    for tok in argv[2:]:
        if "=" in tok:
            key, value = tok.split("=", 1)
            overrides[key] = value
        elif legacy_sigma is None:
            legacy_sigma = tok
        else:
            raise SystemExit(f"bad argument {tok!r}; use k=v overrides")

    if legacy_sigma is not None and "sigma" not in overrides:
        overrides["sigma"] = legacy_sigma

    return argv[1], overrides


def tag_float(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def main(argv: list[str]) -> None:
    preset_name, overrides = parse_args(argv)
    preset = PRESETS[preset_name]
    name = preset["name"]

    explicit_name = overrides.get("name") or overrides.get("label")
    sigma_override = float(overrides["sigma"]) if "sigma" in overrides else None
    gamma_override = float(overrides["gamma"]) if "gamma" in overrides else None
    r_m_override = None
    if "r_m" in overrides:
        r_m_override = float(overrides["r_m"])
    elif "r" in overrides:
        r_m_override = float(overrides["r"])
    Cmag_override = float(overrides["Cmag"]) if "Cmag" in overrides else None

    if explicit_name is not None:
        name = explicit_name
    else:
        if sigma_override is not None:
            name = f"{name}_sigma{sigma_override:g}"
        if gamma_override is not None:
            name = f"{name}_gamma{tag_float(gamma_override)}"
        if r_m_override is not None:
            name = f"{name}_r{tag_float(r_m_override)}"

    mk_kwargs = {"name": name, "T_end": float(overrides.get("T_end", 200.0))}
    if sigma_override is not None:
        mk_kwargs["sigma"] = sigma_override
    cfg = make_config(**mk_kwargs)
    cfg.physics.tau_c = 1.0
    cfg.physics.gamma = 0.8
    cfg.moving_heater.Cmag = 2.0  # sigma defaults to 1.5 in make_config
    if gamma_override is not None:
        cfg.physics.gamma = gamma_override
    if r_m_override is not None:
        cfg.physics.r_m = r_m_override
    if Cmag_override is not None:
        cfg.moving_heater.Cmag = Cmag_override

    cfg.moving_heater.lock_yc = preset["lock_yc"]
    cfg.moving_heater.tracker = preset["tracker"]
    if "band_y" in preset:
        cfg.moving_heater.search_band_y = preset["band_y"]
    if "smooth_sigma" in preset:
        cfg.moving_heater.smooth_sigma = preset["smooth_sigma"]
    cfg.numerics.q_floor = preset["q_floor"]
    cfg.numerics.nu_q = preset["nu_q"]

    cfg.save_figures = parse_bool(overrides.get("save_figures", "true"))
    cfg.output_every = float(overrides.get("output_every", 1.0))

    print(
        f"[{name}] tau_c={cfg.physics.tau_c} r_m={cfg.physics.r_m} "
        f"gamma={cfg.physics.gamma} "
        f"Cmag={cfg.moving_heater.Cmag} sigma={cfg.moving_heater.sx} "
        f"T_end={cfg.T_end} output_every={cfg.output_every} "
        f"save_figures={cfg.save_figures}",
        flush=True,
    )
    print(
        f"[{name}] lock_yc={cfg.moving_heater.lock_yc} "
        f"tracker={cfg.moving_heater.tracker} "
        f"band_y={cfg.moving_heater.search_band_y} "
        f"sigma_track={cfg.moving_heater.smooth_sigma} "
        f"q_floor={cfg.numerics.q_floor} nu_q={cfg.numerics.nu_q}",
        flush=True,
    )

    t0 = time.time()
    res = rc.run(cfg)
    print(f"[{name}] run elapsed {time.time() - t0:.1f}s -> {res.nc_path}", flush=True)
    print(f"[{name}] propagation_c = {res.propagation_c}", flush=True)

    ds = xr.open_dataset(res.nc_path)
    h = ds.h.values
    q = ds.q.values
    QL_end = ds.Q_L.values[-1]
    if np.abs(QL_end).max() > 1e-12:
        y = ds.y.values
        yc = float((np.abs(QL_end).sum(axis=1) * y).sum() / np.abs(QL_end).sum())
    else:
        yc = float("nan")
    asym_h_end = float(np.abs(0.5 * (h[-1] - h[-1][::-1])).max())
    print(
        f"[{name}] SUMMARY max|h|_ever={np.abs(h).max():.3e} "
        f"max|h|_end={np.abs(h[-1]).max():.3e} "
        f"asym_h_end={asym_h_end:.3e} yc(QL)_end={yc:+.4f} "
        f"min(q)={q.min():.3e} max(q)={q.max():.3e}",
        flush=True,
    )
    ds.close()

    if parse_bool(overrides.get("debug_symmetry", "true")):
        print(f"[{name}] running symmetry diagnostic", flush=True)
        subprocess.run(
            [sys.executable, "scripts/debug_y_symmetry.py", "--nc", res.nc_path],
            cwd=REPO,
            check=False,
        )

    if parse_bool(overrides.get("make_gif", "true")):
        gif_stride = overrides.get("gif_stride", "2")
        gif_fps = overrides.get("gif_fps", "8")
        print(
            f"[{name}] rendering 2x2 state GIF "
            f"(stride={gif_stride}, fps={gif_fps})",
            flush=True,
        )
        subprocess.run(
            [
                sys.executable,
                "scripts/make_state_gif.py",
                "--nc",
                res.nc_path,
                "--stride",
                gif_stride,
                "--fps",
                gif_fps,
            ],
            cwd=REPO,
            check=False,
        )

    print(f"[{name}] DONE  figures_dir={res.figure_dir}", flush=True)


if __name__ == "__main__":
    main(sys.argv)
