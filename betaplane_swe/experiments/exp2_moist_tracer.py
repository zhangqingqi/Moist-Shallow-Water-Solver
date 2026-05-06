"""Stage 2 — moisture as a passive tracer over the dry Gill pattern.

Same fixed Q_ext as Stage 1, but with q evolved according to Vallis (2021)
Eqs. (2)-(4) and `gamma = 0` so that condensation does NOT feed back on the
height equation.  This isolates the mechanism check: humidity convergence
should peak east of velocity convergence (Vallis 2021 §4.1, Fig. 3).

Defaults:
    - alpha = 0.5 (V21 Fig. 1 caption); q_s decreases with h.
    - tau_c = 0  (instantaneous saturation cap; V21 §4.1.1 "removed
                  immediately on saturation").
    - C_q   = 0.025 (V20 §4.2.2: lambda = 0.08 day^-1).
"""

from __future__ import annotations

from ..config import (
    ExperimentConfig,
    ExtHeating,
    NumericalParams,
    PhysicalParams,
)
from ..run_case import RunResult, run


def make_config(
    *,
    name: str = "exp2_moist_tracer",
    Nx: int = 500,
    Ny: int = 125,
    T_end: float = 80.0,
    alpha: float = 0.5,
    tau_c: float = 0.0,
) -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        physics=PhysicalParams(
            r_m=0.1,
            tau_rad=10.0,
            gamma=0.0,            # passive moisture: no Q_L feedback
            alpha=alpha,
            tau_c=tau_c,
            C_q=0.025,
            q0=1.0,
            q_g=1.0,
        ),
        numerics=NumericalParams(Nx=Nx, Ny=Ny),
        T_end=T_end,
        output_every=1.0,
        evolve_moisture=True,
        ext_heating=ExtHeating(amp=1.0, sx=0.5, sy=0.5),
        moving_heater=None,
        T_spinup=None,
    )


def main() -> RunResult:
    return run(make_config())


if __name__ == "__main__":      # pragma: no cover
    main()
