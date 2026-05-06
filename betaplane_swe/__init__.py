"""Equatorial beta-plane moist shallow-water solver (Vallis 2021).

This package implements the moist shallow-water equations of Vallis (2021,
QJRMS) on a periodic equatorial channel, in three validated stages:

1. Dry Gill response to a fixed equatorial heat source.
2. Moisture as a passive tracer with a fixed heat source, recovering the
   eastward offset between velocity convergence and moisture convergence.
3. Section 6.2 controlled experiment in which a prescribed-shape latent
   heating region follows the diagnosed condensation centroid, producing
   coherent eastward translation.

All time and length scales are nondimensional with

    L_d = sqrt(c / (2 beta)),     T_0 = 1 / sqrt(2 c beta),     c = sqrt(g H).

In these units c = 1 and beta = 1/2; see `betaplane_swe.config` for the
dimensional reference values (Vallis & Penn 2020, §2.2).
"""

from .config import PhysicalParams, NumericalParams, ExperimentConfig

__all__ = [
    "PhysicalParams",
    "NumericalParams",
    "ExperimentConfig",
]
