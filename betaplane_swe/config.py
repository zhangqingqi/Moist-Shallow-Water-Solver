"""Configuration dataclasses for the beta-plane moist shallow-water solver.

All defaults reproduce the parameter table in the implementation plan, which
in turn is sourced from Vallis & Penn (2020) §2.2 and Vallis (2021) §3-§6.2.

Dimensional reference values (Vallis & Penn 2020 §2.2 / §4.2.2)
---------------------------------------------------------------
    g        = 10        m s^-2
    H        = 30        m
    beta     = 2e-11     m^-1 s^-1
    gamma    = 15        m         (latent heating coefficient)
    tau_rad  = 2         days      (radiative damping time scale)
    C_q      = 0.08      day^-1    (evaporation rate, called lambda in V20)
    q0 = q_g = 1                   (marginally saturated)
    alpha    = 60        (only used when h is dimensional in units of H;
                          we work in h/H so alpha_nd lives in [0, 60])

Derived
-------
    c        = sqrt(g H)             ~ 17.32  m s^-1
    L_d      = sqrt(c / (2 beta))    ~ 6.58e5 m  (~660 km)
    T_0      = 1 / sqrt(2 c beta)    ~ 2.69e4 s  (~7.47 hours)

Vallis (2021) §3 nondimensionalises lengths by L_d, time by T_0 and
velocities by c.  In those units c = 1, beta = 1/2 and f = y/2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional


# ---------------------------------------------------------------------------
# Dimensional reference constants (Vallis & Penn 2020 §2.2 unless noted)
# ---------------------------------------------------------------------------
G_DIM = 10.0           # m s^-2
H_DIM = 30.0           # m
BETA_DIM = 2.0e-11     # m^-1 s^-1
C_DIM = (G_DIM * H_DIM) ** 0.5                    # ~17.32 m s^-1
LD_DIM = (C_DIM / (2.0 * BETA_DIM)) ** 0.5        # ~6.58e5 m
T0_DIM = 1.0 / (2.0 * C_DIM * BETA_DIM) ** 0.5    # ~2.69e4 s

GAMMA_DIM = 15.0          # m         (V20 §4.2.2)
TAU_RAD_DIM = 2.0 * 86400.0  # s      (V20 §4.2.2: "few days")
CQ_DIM = 0.08 / 86400.0   # s^-1      (V20 §4.2.2: lambda = 0.08 day^-1)


# ---------------------------------------------------------------------------
# Physical (nondimensional) parameters
# ---------------------------------------------------------------------------
@dataclass
class PhysicalParams:
    """Nondimensional physical parameters used by the solver.

    Defaults follow the Vallis (2021) §3 scaling

        L_d = sqrt(c / (2 beta)),    T_0 = 1 / sqrt(2 c beta),    c = sqrt(g H)

    so that c = 1 and beta = 1/2 in code units.
    """

    # Geometry / equation prefactors
    c: float = 1.0
    beta: float = 0.5            # f = beta * y

    # Linear damping (Vallis 2021 §4.1: epsilon = 0.1 for u, v and h)
    r_m: float = 0.1             # Rayleigh drag on momentum
    tau_rad: float = 10.0        # Q_R = -h / tau_rad

    # Latent heat coefficient (gamma_dim / H_dim = 15 / 30 = 0.5).
    # Set to 0.0 in Stage 1 (dry) and Stage 2 (passive moisture) experiments;
    # used in Stage 3 only as a prefactor for the moving Q_L heater.
    gamma: float = 0.5

    # Moisture parameters (Vallis 2021 §3 Eqs. 2-4)
    q0: float = 1.0
    q_g: float = 1.0
    alpha: float = 0.5           # V21 Fig. 1 caption value; can be raised to ~2

    # Condensation regime:
    #   tau_c = 0  -> instantaneous saturation cap each step (q <- min(q, q_s)).
    #   tau_c > 0  -> finite-rate condensation C = max(q - q_s, 0) / tau_c.
    tau_c: float = 0.0

    # Evaporation rate (Vallis 2020: lambda = 0.08 day^-1 ~ 0.025 in T_0 units)
    C_q: float = 0.025


# ---------------------------------------------------------------------------
# Numerical parameters
# ---------------------------------------------------------------------------
@dataclass
class NumericalParams:
    """Grid, time-stepping and dissipation parameters.

    Defaults follow Vallis (2021) §4.1.1: 40 x 10 deformation radii, 500 grid
    points in x with dx = 0.08, AB3 timestepping.
    """

    # Channel domain (in units of L_d)
    Lx: float = 40.0
    Ly: float = 10.0             # y in [-Ly/2, Ly/2] = [-5, 5]
    Nx: int = 500
    Ny: int = 125

    # Time-stepping: dt < 0.2 * dx / c = 0.016; we use 0.01 to leave headroom.
    dt: float = 0.01

    # Sponge layer (raised-cosine in outermost frac of y on each side).
    sponge_frac: float = 0.12
    sponge_strength: float = 1.0

    # Optional small Laplacian smoother on q only.
    nu_q: float = 0.0

    # If True, floor q at 0 each step (after the saturation cap).  Prevents
    # the AB3 + 1st-order upwind combo from driving q negative in the
    # nonlinear regime, which otherwise lets condensation/evaporation run
    # away once an asymmetric instability saturates.
    q_floor: bool = False


# ---------------------------------------------------------------------------
# Experiment / forcing configuration
# ---------------------------------------------------------------------------
HeatingShape = Literal["isotropic", "meridional", "zonal"]


@dataclass
class ExtHeating:
    """Fixed Gaussian external heat source Q_ext (Vallis 2020 Eq. 10).

        Q_ext(x, y) = h0 * exp( -((x - x0)^2 + (y - y0)^2) / (L_d / 2)^2 )

    The default (sx = sy = 0.5) gives a Gill-style compact heater of
    horizontal scale 0.5 L_d; V21 Fig. 1 caption uses "amplitude unity".

    Here `amp` is the user-facing heating strength in the same sense as h0
    above (see `forcing.make_ext_heating_field` for the sign that maps
    positive amp into the height equation).  For nondimensional theory with
    resting depth scale H_bar = 1, a compact radiative scaling for the
    perturbation height amplitude is H ~ amp / tau_rad (amp and tau_rad from
    `PhysicalParams`).
    """

    amp: float = 1.0
    x0: Optional[float] = None   # default: Lx / 2
    y0: float = 0.0
    sx: float = 0.5              # half-width in x (units of L_d)
    sy: float = 0.5              # half-width in y (units of L_d)


@dataclass
class MovingHeater:
    """Condensation-following Q_L template used in Stage 3 (V21 §6.2).

        Q_L(x, y, t) = -gamma * Cmag *
                       exp( -((x - xc)^2 / sx^2 + (y - yc)^2 / sy^2) )

    The amplitude `Cmag` and the shape (sx, sy) are *prescribed* and held
    fixed; only the centroid (xc, yc) is updated each step from the
    diagnosed condensation field.
    """

    shape: HeatingShape = "isotropic"
    Cmag: float = 1.0            # multiplied by params.gamma
    sx: float = 1.5              # zonal half-width (L_d)
    sy: float = 1.5              # meridional half-width (L_d)

    # Centroid diagnostic settings.
    threshold_frac: float = 0.2  # only points with C > frac * max(C) contribute
    smoothing_alpha: float = 0.1  # xc_new = (1-a) * xc_old + a * xc_diag
    lock_yc: bool = False        # if True, yc of the heater is pinned to 0

    # Tracker mode for the heater centre:
    #   "centroid"    -> threshold-weighted centroid of C  (default; V21 §6.2)
    #   "max_smooth"  -> argmax of an equatorially masked & Gaussian-smoothed C
    tracker: Literal["centroid", "max_smooth"] = "centroid"
    # Half-width (in L_d) of the equatorial search band used when
    # tracker == "max_smooth".  Points with |y| > band_y are ignored.
    search_band_y: float = 2.0
    # Gaussian-filter sigma (in grid points) applied to C before argmax.
    smooth_sigma: float = 1.0


@dataclass
class ExperimentConfig:
    """Top-level experiment description bundling physics, numerics and forcing."""

    name: str
    physics: PhysicalParams = field(default_factory=PhysicalParams)
    numerics: NumericalParams = field(default_factory=NumericalParams)

    # Total run time in nondimensional units (T_0).
    T_end: float = 80.0

    # Output cadence (in nondimensional time).
    output_every: float = 1.0

    # Whether to evolve moisture at all.
    evolve_moisture: bool = False

    # Stage 1/2 fixed external heater. Pass None to disable.
    ext_heating: Optional[ExtHeating] = None

    # Stage 3 moving-heater. Pass None to disable.
    moving_heater: Optional[MovingHeater] = None

    # Stage 3 spin-up duration (during which only ext_heating is active);
    # afterwards Q_ext switches off and Q_L follows condensation centroid.
    T_spinup: Optional[float] = None

    # Output paths (relative to the package root).
    output_dir: str = "output"
    figure_dir: str = "figures"

    # Save figure snapshots at every output time?
    save_figures: bool = True


__all__ = [
    "PhysicalParams",
    "NumericalParams",
    "ExtHeating",
    "MovingHeater",
    "ExperimentConfig",
    "G_DIM",
    "H_DIM",
    "BETA_DIM",
    "C_DIM",
    "LD_DIM",
    "T0_DIM",
    "GAMMA_DIM",
    "TAU_RAD_DIM",
    "CQ_DIM",
]
