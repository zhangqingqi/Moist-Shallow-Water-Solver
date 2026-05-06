# dev/

Exploratory and diagnostic scripts that informed the published solver but
are not part of the reproduction workflow for `exp{1,2,3}_*`. Kept in the
repo for provenance.

## scripts/

| script                          | what it did                                                                                                |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `debug_y_symmetry.py`           | Antisymmetry-along-y diagnostic. Used to locate the Stage-3 spurious blow-up (`lock_yc=True` is the fix).  |
| `compare_exp3_long_fixes.py`    | Side-by-side of the `R0_baseline` ... `R5_maxsmooth` iteration that converged on `lock_yc`.                |
| `fit_centre_steady_simple.py`   | Steady-state fit of the two-centre Vallis ODE (`X_P = -div(u)` centroid, `X_C = C` centroid).              |
| `fit_centre_ode_exp3.py`        | Full two-centre ODE fit with several alternative `(X_P, X_C)` definitions for robustness.                  |
| `fit_centre_divargmax_eq.py`    | Refit using equator-only argmax centres for `-div(u)` and `-div(uq)`.                                      |
| `theory_k_from_fields_exp3.py`  | Estimate `k1, k2, ΔX` from field scalings and overlay the ODE track on the simulation.                     |

These were used to develop and validate the toy two-centre interpretation of
the moist Gill response; the final propagation-speed numbers in the README
come from `scripts/analyze_R5_param_sweep.py`, not from these fits.
