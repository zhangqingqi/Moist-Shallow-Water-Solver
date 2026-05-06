"""Stage 3 — Section 6.2 condensation-following coherent latent heater.

Spin-up phase: same fixed Q_ext as Stages 1/2, with humidity active and
gamma = 0 (passive tracer).  After T_spinup, Q_ext is switched off and a
prescribed-shape latent heater Q_L follows the diagnosed condensation
centroid (`forcing.condensation_centroid`).  Per the user note in the
implementation plan we use only the isotropic Gaussian template; the
meridionally / zonally elongated variants are deferred.

Expected propagation speed: ~0.18c (Vallis 2021 §6.2).
"""

from __future__ import annotations

from ..config import (
    ExperimentConfig,
    ExtHeating,
    MovingHeater,
    NumericalParams,
    PhysicalParams,
)
from ..run_case import RunResult, run


def make_config(
    *,
    name: str = "exp3_moving_heating",
    Nx: int = 500,
    Ny: int = 125,
    T_spinup: float = 30.0,
    T_end: float = 90.0,
    alpha: float = 0.5,
    Cmag: float = 1.0,
    sigma: float = 1.5,
) -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        physics=PhysicalParams(
            r_m=0.1,
            tau_rad=10.0,
            gamma=0.5,                  # latent heat coefficient (= gamma_dim / H)
            alpha=alpha,
            tau_c=0.0,
            C_q=0.025,
            q0=1.0,
            q_g=1.0,
        ),
        numerics=NumericalParams(Nx=Nx, Ny=Ny),
        T_end=T_end,
        output_every=1.0,
        evolve_moisture=True,
        ext_heating=ExtHeating(amp=1.0, sx=0.5, sy=0.5),
        moving_heater=MovingHeater(
            shape="isotropic",
            Cmag=Cmag,
            sx=sigma,
            sy=sigma,
            threshold_frac=0.2,
            smoothing_alpha=0.1,
        ),
        T_spinup=T_spinup,
    )


def main() -> RunResult:
    return run(make_config())


if __name__ == "__main__":      # pragma: no cover
    main()
