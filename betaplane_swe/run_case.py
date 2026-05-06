"""Top-level driver: runs an `ExperimentConfig` end-to-end."""

from __future__ import annotations

import os
import time as _time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .config import ExperimentConfig
from .diagnostics import field_centroid, kinetic_energy, propagation_speed
from .dynamics import compute_rhs, enforce_bcs
from .forcing import (
    condensation_centroid,
    condensation_max_smooth,
    latent_template,
    make_ext_heating_field,
)
from .grid import make_grid, make_sponge
from .io import NCLogger
from .moisture import qsat
from .plots import (
    save_center_track,
    save_equatorial_slice,
    save_hovmoller,
    save_state_figure,
)
from .state import State
from .stepping import AB3Stepper


@dataclass
class RunResult:
    """Container with everything a caller might want after a run."""

    cfg: ExperimentConfig
    times: np.ndarray
    h_eq: np.ndarray            # (Nt, Nx) equatorial slice of h
    centers_h: np.ndarray       # (Nt,)  x-centroid of -h
    centers_C: np.ndarray       # (Nt,)  x-centroid of C (NaN where C ~ 0)
    centers_Q: np.ndarray       # (Nt,)  x-centroid of moving heater (NaN if off)
    centers_div: np.ndarray     # (Nt,)  x-argmax of -div(u) in |y|<=3 L_d
    centers_divuq: np.ndarray   # (Nt,)  x-argmax of -div(uq), NaN if dry
    propagation_c: float        # estimated dx/dt of -h centroid (units: c)
    nc_path: str
    figure_dir: str
    final_state: State
    diagnostics: dict = field(default_factory=dict)


def _diagnose_condensation(
    h: np.ndarray,
    q: np.ndarray,
    params,
    dt: float,
    evolve_moisture: bool,
) -> np.ndarray:
    """Return the per-time-step condensation rate `C` at the *current* state.

    This must be called BEFORE the saturation cap `q <- min(q, q_s)` is
    applied, otherwise the excess is zero everywhere when `tau_c <= 0`.

    For instantaneous condensation (`tau_c <= 0`) we return

        C = max(q - q_s, 0) / dt

    which is the rate at which moisture is being removed by the saturation
    cap (units of [q] / [time]).  For finite-rate condensation we return
    `max(q - q_s, 0) / tau_c`.  In both cases the spatial pattern is the
    same and is the field whose centroid drives the moving heater.
    """
    if not evolve_moisture:
        return np.zeros_like(q)
    qs = qsat(h, params.q0, params.alpha)
    excess = np.maximum(q - qs, 0.0)
    if params.tau_c > 0.0:
        return excess / params.tau_c
    return excess / max(dt, 1.0e-30)


def run(cfg: ExperimentConfig) -> RunResult:
    physics = cfg.physics
    numerics = cfg.numerics

    # Resolve output paths relative to the package root if not absolute.
    pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dir = (
        cfg.output_dir
        if os.path.isabs(cfg.output_dir)
        else os.path.join(pkg_root, cfg.output_dir)
    )
    fig_dir = (
        cfg.figure_dir
        if os.path.isabs(cfg.figure_dir)
        else os.path.join(pkg_root, cfg.figure_dir, cfg.name)
    )
    os.makedirs(out_dir, exist_ok=True)
    if cfg.save_figures:
        os.makedirs(fig_dir, exist_ok=True)

    grid = make_grid(numerics.Lx, numerics.Ly, numerics.Nx, numerics.Ny, physics.beta)
    sponge_mask = make_sponge(grid.y, numerics.sponge_frac, numerics.sponge_strength)

    # Initial state (rest, q = q_g everywhere).
    state = State.zeros(numerics.Ny, numerics.Nx)
    if cfg.evolve_moisture:
        state.q[:] = physics.q_g

    Q_ext_field = make_ext_heating_field(cfg.ext_heating, grid.X, grid.Y, numerics.Lx)

    moving_heater = cfg.moving_heater
    centroid_prev: Optional[tuple[float, float]] = None
    Q_L_field = np.zeros_like(grid.X)

    logger = NCLogger(
        path=os.path.join(out_dir, f"{cfg.name}.nc"),
        x=grid.x,
        y=grid.y,
        attrs={
            "Lx": numerics.Lx,
            "Ly": numerics.Ly,
            "dx": grid.dx,
            "dy": grid.dy,
            "dt": numerics.dt,
            "beta": physics.beta,
            "r_m": physics.r_m,
            "tau_rad": physics.tau_rad,
            "alpha": physics.alpha,
            "tau_c": physics.tau_c,
            "C_q": physics.C_q,
            "gamma": physics.gamma,
            "q0": physics.q0,
            "q_g": physics.q_g,
            "T_end": cfg.T_end,
            "T_spinup": -1.0 if cfg.T_spinup is None else cfg.T_spinup,
            "evolve_moisture": int(cfg.evolve_moisture),
            "moving_Cmag": np.nan if moving_heater is None else moving_heater.Cmag,
            "moving_sx": np.nan if moving_heater is None else moving_heater.sx,
            "moving_sy": np.nan if moving_heater is None else moving_heater.sy,
            "moving_search_band_y": (
                np.nan if moving_heater is None else moving_heater.search_band_y
            ),
            "moving_smooth_sigma": (
                np.nan if moving_heater is None else moving_heater.smooth_sigma
            ),
        },
    )

    centers_h: List[float] = []
    centers_C: List[float] = []
    centers_Q: List[float] = []
    centers_div: List[float] = []     # x-argmax of -div(u) within |y|<=3 L_d
    centers_divuq: List[float] = []   # x-argmax of -div(uq), moisture only
    energy: List[float] = []
    output_times: List[float] = []
    h_slices: List[np.ndarray] = []
    # Search band for the max-div centroid (V21 §6.2 disturbance lives near eq).
    div_search_band_y: float = 3.0
    # Running last-known-good centre of -h (avoids NaN poisoning of prev_x).
    last_h_x: float = float("nan")

    # Pack into AB3-friendly array and define a closure over current Q_L.
    # Sign convention (V20 §2.2, V21 §3): heating drives lower-tropospheric
    # height `h` *down*, so Q_L = -gamma * C with C >= 0 (and Q_ext is
    # already stored with its physical sign by `make_ext_heating_field`).
    # `Q_L_field` carries the positive Gaussian condensation envelope; we
    # apply the negative sign here.
    def rhs(state_packed: np.ndarray, t: float) -> np.ndarray:
        u, v, h, q = state_packed[0], state_packed[1], state_packed[2], state_packed[3]
        if (
            moving_heater is not None
            and cfg.T_spinup is not None
            and t >= cfg.T_spinup
        ):
            Q_ext = np.zeros_like(h)
            Q_L = -physics.gamma * Q_L_field
        else:
            Q_ext = Q_ext_field
            Q_L = np.zeros_like(h)

        tend = compute_rhs(
            u,
            v,
            h,
            q,
            grid,
            physics,
            Q_ext,
            Q_L,
            evolve_moisture=cfg.evolve_moisture,
            sponge_mask=sponge_mask,
            nu_q=numerics.nu_q,
        )
        return np.stack([tend.du, tend.dv, tend.dh, tend.dq], axis=0)

    stepper = AB3Stepper(rhs)

    Nsteps = int(np.round(cfg.T_end / numerics.dt))
    out_step = max(1, int(np.round(cfg.output_every / numerics.dt)))

    packed = state.pack()
    t = 0.0

    t_wall_start = _time.time()

    for step in range(Nsteps + 1):
        # Apply BCs to the current packed state.
        u_arr, v_arr, h_arr, q_arr = packed[0], packed[1], packed[2], packed[3]
        enforce_bcs(u_arr, v_arr, h_arr, q_arr)

        # IMPORTANT: diagnose condensation BEFORE clipping q to saturation.
        # When `tau_c <= 0` (instantaneous saturation cap) the excess
        # `max(q - q_s, 0)` would be zero after clipping; the diagnostic C
        # we use here is what gets centroid-tracked by the moving heater.
        C_field = _diagnose_condensation(
            h_arr, q_arr, physics, numerics.dt, cfg.evolve_moisture
        )

        # Now apply the saturation cap when condensation is instantaneous.
        if cfg.evolve_moisture and physics.tau_c <= 0.0:
            qs = qsat(h_arr, physics.q0, physics.alpha)
            q_arr[:] = np.minimum(q_arr, qs)

        # Optional positivity floor.  AB3 + 1st-order upwind is not
        # positivity-preserving in the nonlinear regime; once q dips below 0,
        # the saturation cap stops constraining it and evaporation +
        # condensation run away.
        if cfg.evolve_moisture and numerics.q_floor:
            np.maximum(q_arr, 0.0, out=q_arr)

        # Logging and figure output.
        if step % out_step == 0 or step == Nsteps:
            energy.append(kinetic_energy(u_arr, v_arr))

            # Last known finite centroid (the running estimate sits in
            # `last_h_x`); pass `None` if we never had one so that
            # field_centroid does not try to wrap-around an unknown seam.
            prev_h_x = last_h_x if np.isfinite(last_h_x) else None
            ce_h = field_centroid(
                -h_arr,                # use -h to track depression
                grid.x,
                grid.y,
                threshold_frac=0.5,
                Lx=numerics.Lx,
                prev_x=prev_h_x,
            )
            if ce_h is None:
                centers_h.append(np.nan)
            else:
                last_h_x = ce_h[0]
                centers_h.append(ce_h[0])

            if cfg.evolve_moisture:
                ce_C = condensation_centroid(
                    C_field,
                    grid.x,
                    grid.y,
                    threshold_frac=0.2,
                    prev=centroid_prev,
                    Lx=numerics.Lx,
                )
                if ce_C is not None:
                    centroid_prev = ce_C
                    centers_C.append(ce_C[0])
                else:
                    centers_C.append(np.nan)
            else:
                centers_C.append(np.nan)

            if (
                moving_heater is not None
                and cfg.T_spinup is not None
                and t >= cfg.T_spinup
                and centroid_prev is not None
            ):
                centers_Q.append(centroid_prev[0])
            else:
                centers_Q.append(np.nan)

            # Argmax-of-divergence centres on the equator-band (|y|<=3 L_d):
            #   X_div   = argmax_x(-div(u))   = mass-flux convergence peak
            #   X_divuq = argmax_x(-div(uq))  = moisture-flux convergence peak
            ndu = -(
                (np.roll(u_arr, -1, axis=1) - np.roll(u_arr, 1, axis=1))
                / (2.0 * grid.dx)
                + np.gradient(v_arr, grid.dy, axis=0)
            )
            band = np.abs(grid.y) <= div_search_band_y
            sub = ndu[band, :]
            j_d, i_d = np.unravel_index(int(np.argmax(sub)), sub.shape)
            centers_div.append(float(grid.x[i_d]))

            if cfg.evolve_moisture:
                uq = u_arr * q_arr
                vq = v_arr * q_arr
                nduq = -(
                    (np.roll(uq, -1, axis=1) - np.roll(uq, 1, axis=1))
                    / (2.0 * grid.dx)
                    + np.gradient(vq, grid.dy, axis=0)
                )
                sub_uq = nduq[band, :]
                j_uq, i_uq = np.unravel_index(int(np.argmax(sub_uq)), sub_uq.shape)
                centers_divuq.append(float(grid.x[i_uq]))
            else:
                centers_divuq.append(np.nan)

            output_times.append(t)
            j_eq = int(np.argmin(np.abs(grid.y)))
            h_slices.append(h_arr[j_eq, :].copy())

            past_spinup = (
                moving_heater is not None
                and cfg.T_spinup is not None
                and t >= cfg.T_spinup
            )
            # Log the forcing fields with the SAME sign that enters the height
            # equation: Q_ext is already negative-for-heating (V20 §2.2),
            # and Q_L = -gamma * Q_L_field in the post-spin-up phase.
            twoD = {
                "u": u_arr,
                "v": v_arr,
                "h": h_arr,
                "Q_ext": Q_ext_field if not past_spinup else np.zeros_like(h_arr),
                "Q_L": (
                    -physics.gamma * Q_L_field
                    if past_spinup
                    else np.zeros_like(h_arr)
                ),
            }
            if cfg.evolve_moisture:
                twoD["q"] = q_arr
                twoD["C"] = C_field
            scalars = {
                "KE": energy[-1],
                "max_abs_h": float(np.max(np.abs(h_arr))),
                "center_h_x": centers_h[-1],
                "center_C_x": centers_C[-1],
                "center_Q_x": centers_Q[-1],
                "center_div_x": centers_div[-1],
                "center_divuq_x": centers_divuq[-1],
            }
            logger.append(t, twoD, scalars)

            if cfg.save_figures:
                fig_path = os.path.join(
                    fig_dir, f"state_{step:06d}_t{t:08.3f}.png"
                )
                save_state_figure(
                    fig_path,
                    grid.x,
                    grid.y,
                    h=h_arr,
                    u=u_arr,
                    v=v_arr,
                    q=q_arr if cfg.evolve_moisture else None,
                    C=C_field if cfg.evolve_moisture else None,
                    Q=twoD["Q_ext"] + twoD["Q_L"],
                    title=f"{cfg.name}  t = {t:.2f} T_0",
                )

            print(
                f"[{cfg.name}] step {step:6d}  t={t:7.3f}  KE={energy[-1]:.3e}  "
                f"max|h|={np.max(np.abs(h_arr)):.3e}  centre_h_x={centers_h[-1]:.3f}",
                flush=True,
            )

        if step == Nsteps:
            break

        # If we're past spinup and have a moving heater, update its centroid
        # (with smoothing) using the C_field diagnosed above (i.e. before
        # the saturation clip).
        if (
            moving_heater is not None
            and cfg.T_spinup is not None
            and t >= cfg.T_spinup
            and cfg.evolve_moisture
        ):
            if moving_heater.tracker == "max_smooth":
                ce = condensation_max_smooth(
                    C_field,
                    grid.x,
                    grid.y,
                    band_y=moving_heater.search_band_y,
                    sigma=moving_heater.smooth_sigma,
                )
            else:
                ce = condensation_centroid(
                    C_field,
                    grid.x,
                    grid.y,
                    threshold_frac=moving_heater.threshold_frac,
                    prev=centroid_prev,
                    Lx=numerics.Lx,
                )
            if ce is not None:
                if centroid_prev is None:
                    centroid_prev = (ce[0], 0.0 if moving_heater.lock_yc else ce[1])
                else:
                    a = moving_heater.smoothing_alpha
                    # Smoothed update with periodic-x handling
                    dx = ce[0] - centroid_prev[0]
                    dx = (dx + 0.5 * numerics.Lx) % numerics.Lx - 0.5 * numerics.Lx
                    new_xc = centroid_prev[0] + a * dx
                    new_xc = float(np.mod(new_xc, numerics.Lx))
                    if moving_heater.lock_yc:
                        new_yc = 0.0
                    else:
                        new_yc = (1.0 - a) * centroid_prev[1] + a * ce[1]
                    centroid_prev = (new_xc, new_yc)
                Q_L_field = latent_template(
                    grid.X,
                    grid.Y,
                    xc=centroid_prev[0],
                    yc=centroid_prev[1],
                    cfg=moving_heater,
                    Lx=numerics.Lx,
                )

        packed, t = stepper.step(packed, t, numerics.dt)

    # Persist NetCDF.
    logger.save()

    times_arr = np.asarray(output_times, dtype=float)
    h_eq_arr = np.asarray(h_slices)
    centers_h_arr = np.asarray(centers_h, dtype=float)
    centers_C_arr = np.asarray(centers_C, dtype=float)
    centers_Q_arr = np.asarray(centers_Q, dtype=float)
    centers_div_arr = np.asarray(centers_div, dtype=float)
    centers_divuq_arr = np.asarray(centers_divuq, dtype=float)

    # Propagation speed: only meaningful when moisture is on and we have a track.
    if cfg.T_spinup is not None and np.isfinite(centers_h_arr[-1]):
        post = times_arr >= cfg.T_spinup
        prop_c = propagation_speed(
            list(times_arr[post]), list(centers_h_arr[post]), Lx=numerics.Lx
        )
    else:
        prop_c = float("nan")

    if cfg.save_figures:
        final_C = _diagnose_condensation(
            h_arr, q_arr, physics, numerics.dt, cfg.evolve_moisture
        )
        save_equatorial_slice(
            os.path.join(fig_dir, "equatorial_slice_final.png"),
            grid.x,
            grid.y,
            h=h_arr,
            u=u_arr,
            v=v_arr,
            q=q_arr if cfg.evolve_moisture else None,
            C=final_C if cfg.evolve_moisture else None,
            title=f"{cfg.name} final equatorial slice",
        )
        save_hovmoller(
            os.path.join(fig_dir, "hovmoller_h_eq.png"),
            grid.x,
            times_arr,
            h_eq_arr,
            title=f"{cfg.name} h(x, y=0, t)",
        )
        save_center_track(
            os.path.join(fig_dir, "center_track.png"),
            times_arr,
            centers_h=centers_h_arr,
            centers_C=centers_C_arr,
            centers_Q=centers_Q_arr,
            centers_div=centers_div_arr,
            centers_divuq=centers_divuq_arr,
            title=f"{cfg.name}: centroid tracks",
        )

        # Build a state-evolution GIF with the divergence-max markers.
        try:
            from .animate import save_state_gif

            save_state_gif(
                logger.path,
                os.path.join(fig_dir, "gif"),
                stride=max(1, len(times_arr) // 200),  # cap ~200 frames
                fps=8.0,
                verbose=True,
            )
        except Exception as exc:
            print(f"[{cfg.name}] GIF generation skipped: {exc}", flush=True)

    final_state = State.from_packed(packed, t)
    elapsed = _time.time() - t_wall_start
    print(
        f"[{cfg.name}] finished {Nsteps} steps in {elapsed:.1f} s  "
        f"-> {logger.path}"
    )

    return RunResult(
        cfg=cfg,
        times=times_arr,
        h_eq=h_eq_arr,
        centers_h=centers_h_arr,
        centers_C=centers_C_arr,
        centers_Q=centers_Q_arr,
        centers_div=centers_div_arr,
        centers_divuq=centers_divuq_arr,
        propagation_c=prop_c,
        nc_path=logger.path,
        figure_dir=fig_dir,
        final_state=final_state,
        diagnostics={
            "KE": np.asarray(energy, dtype=float),
        },
    )


__all__ = ["run", "RunResult"]
