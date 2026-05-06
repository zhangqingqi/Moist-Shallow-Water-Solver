"""Stage 1 — dry beta-plane Gill response to a fixed equatorial heat source.

Reproduces the canonical Matsuno-Gill pattern (Vallis 2021 Fig. 2a / Vallis &
Penn 2020 Fig. 3a) by integrating the linear shallow-water equations on an
equatorial beta-plane with periodic x and walled y, no moisture.

Parameters follow the Stage 1 block of the implementation plan:
    - Q_ext : Gaussian centered at (Lx/2, 0) with sx = sy = 0.5 L_d, amplitude 1.
    - epsilon = 0.1 (Gill canonical drag) on u, v and h.
    - 40 x 10 L_d domain, 500 x 125 grid, dt = 0.01, T_end = 80.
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
    name: str = "exp1_dry_gill",
    Nx: int = 500,
    Ny: int = 125,
    T_end: float = 80.0,
) -> ExperimentConfig:
    return ExperimentConfig(
        name=name,
        physics=PhysicalParams(
            r_m=0.1,
            tau_rad=10.0,
            gamma=0.0,
            alpha=0.0,
            tau_c=0.0,
            C_q=0.0,
        ),
        numerics=NumericalParams(Nx=Nx, Ny=Ny),
        T_end=T_end,
        output_every=1.0,
        evolve_moisture=False,
        ext_heating=ExtHeating(amp=1.0, sx=0.5, sy=0.5),
        moving_heater=None,
        T_spinup=None,
    )


def main() -> RunResult:
    return run(make_config())


if __name__ == "__main__":      # pragma: no cover
    main()
