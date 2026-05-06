# betaplane_swe

A clean, modular Python solver for the moist shallow-water equations on an
equatorial beta-plane channel, implementing
**Vallis (2021),** *"Distilling the mechanism for the Madden–Julian Oscillation
into a simple model"* (Quart. J. Roy. Met. Soc. **147**, 3032–3052) up to and
including Section 6.2.

The package is intentionally separate from spherical-harmonic global SWE
solvers — Vallis (2021) is formulated on a periodic equatorial channel with
finite-difference-friendly geometry, so a parallel package is faster to
debug and easier to validate against the figures of the paper.

## What it reproduces

| Stage | experiment                         | reference                    | result in this code                                |
| ----- | ---------------------------------- | ---------------------------- | -------------------------------------------------- |
| 1     | Dry Gill response                  | V21 Fig. 2a / V20 Fig. 3a    | Kelvin lobe + two off-equatorial Rossby gyres; centroid of `-h` shifts ~1.2 L_d east of the heat source |
| 2     | Moisture as passive tracer         | V21 §4.1, Fig. 3, Fig. 4(b)  | Eastward `-∇·(uq)` offset reproduced; widening the source to `σ_x ≈ 2 L_d` and reducing damping to `r ≈ 0.05` recovers V21's "~1 L_d" shift |
| 3     | §6.2 moving latent heater          | V21 §6.2                     | Coherent eastward translation; propagation speed ~ 0.05 c at default parameters, up to ~ 0.10 c with linear-regime-ceiling tuning (V21 reports ~ 0.18 c — see notes below) |

A more detailed audit (full parameter table, equation references, and observed
results) is in [`PLAN.md`](PLAN.md).

## Installation

```sh
mamba env create -f environment.yml
mamba activate mjo_betaplane
pip install -e .
```

## Quickstart

The three staged experiments can be run from the project root without
installing the package, since `betaplane_swe/` is on the path:

```sh
python -m betaplane_swe exp1_dry_gill
python -m betaplane_swe exp2_moist_tracer
python -m betaplane_swe exp3_moving_heating
```

Each writes a NetCDF time series to `output/` and a figure set to
`figures/<exp_name>/` (both gitignored).

To reproduce the published-figure analogues:

```sh
python scripts/plot_v21_fig2.py        # Vallis 2021 Fig. 2 reproduction
python scripts/plot_v21_fig4.py        # Vallis 2021 Fig. 4(b) reproduction
python scripts/plot_v21_fig5.py        # Vallis 2021 Fig. 5 reproduction
python scripts/plot_v20_fig3.py        # Vallis & Penn 2020 Fig. 3
python scripts/plot_v20_fig4.py        # Vallis & Penn 2020 Fig. 4
```

The Stage-3 propagation-speed sensitivity sweep (varying `gamma`, `r_m`,
`sigma`) is driven by Slurm via `jobs/submit_R5_param_sweep.sh` and analyzed
with `scripts/analyze_R5_param_sweep.py`.

## Equations solved (nondimensional)

Vallis (2021) §3, scaled with `L_d = sqrt(c/(2β))`, `T_0 = 1/sqrt(2cβ)`,
velocity `c = sqrt(gH)`. In code units `c = 1`, `β = 1/2`:

```
u_t -  f v        = -h_x          - r_m u
v_t +  f u        = -h_y          - r_m v
h_t + (u_x + v_y) = -h/τ_rad + Q_ext + Q_L
q_t + (q u)_x + (q v)_y = E - C
```

with closures

```
f   = β y                                       (β = 1/2)
q_s = q0 · exp(-α h)                            (V21 Eq. 3)
C   = max(q - q_s, 0) / τ_c                     (τ_c → 0: instantaneous saturation cap)
E   = C_q · max(q_g - q, 0)                     (V21 Eq. 4)
Q_R = -h / τ_rad
Q_L = -γ C        (off in Stage 1/2; prescribed Gaussian moving heater in Stage 3)
```

Sign convention follows V20 §2.2: in the baroclinic-mode interpretation `h`
is the lower-tropospheric height and `h/H ~ -dT/T0`, so positive heating
drives `h` *down*. Users specify forcing in the natural "positive-heating"
convention; the negative sign is applied internally.

Default parameter values and source citations are in
[`betaplane_swe/config.py`](betaplane_swe/config.py).

## Numerical method

- 2nd-order centred differences for `h`-gradients and the divergence.
- Periodic in `x` (via `np.roll`); meridional walls with `v = 0` Dirichlet
  and `u_y = h_y = q_y = 0` Neumann (row-copy enforcement after each step).
- Outer 12 % of `y` on each side is a sponge layer (raised-cosine ramp,
  max relaxation rate `1/T_0`) that relaxes `u, v, h_anom` to zero and `q`
  to `q_g`.
- Moisture: 1st-order flux-form donor-cell upwind — positivity-preserving
  and conservative.
- Time integration: AB3 with Euler / AB2 startup.
- Optional weak `ν_q ∇²q` smoothing (off by default).

## Repository layout

```
betaplane_swe/
├── betaplane_swe/             package
│   ├── config.py              PhysicalParams, NumericalParams, ExperimentConfig
│   ├── grid.py                channel grid, finite-difference operators, sponge
│   ├── state.py               State container (u, v, h, q, t)
│   ├── forcing.py             fixed external heating, condensation centroid, moving-heater template
│   ├── moisture.py            saturation humidity, evaporation, condensation, upwind advection
│   ├── dynamics.py            RHS for u, v, h, q
│   ├── stepping.py            AB3 with Euler/AB2 startup
│   ├── diagnostics.py         centroids, propagation speed, kinetic energy
│   ├── io.py                  xarray NetCDF logger
│   ├── plots.py               map / equatorial / Hovmoller / centre-track plots
│   ├── run_case.py            main time-loop driver
│   ├── experiments/           exp1_dry_gill.py, exp2_moist_tracer.py, exp3_moving_heating.py
│   └── tests/                 pytest unit tests (grid, advection, centroid)
├── scripts/                   one-off analysis: paper-figure reproductions, GIF builders, sweep analyzer
├── jobs/                      Slurm submit scripts for HPC sweeps
├── dev/                       exploratory / diagnostic scripts (see dev/README.md)
├── output/  (gitignored)      NetCDF time series produced by each run
├── figures/ (gitignored)      PNG snapshots and analysis figures
├── PLAN.md                    full implementation plan with parameter audit and observed results
├── pyproject.toml
└── environment.yml
```

## Tests

```sh
pytest betaplane_swe/tests
```

## On the V21 §6.2 propagation speed

V21 reports an eastward propagation speed of ~ 0.18 c for the moving-heater
experiment. At default parameters this code recovers ~ 0.05 c; pushing the
latent-heating amplitude (`γ`, `Cmag`) toward the linear-regime ceiling
reaches ~ 0.10 c. The remaining factor of ~ 1.7 plausibly reflects numerical
diffusion in the 1st-order upwind moisture advection — `tau_c → 0`
(instantaneous saturation cap) suppresses the eastward overshoot of `q − q_s`
that V21 §6.2 invokes for propagation. See [`PLAN.md`](PLAN.md) for the
`tau_c` sweep that supports this interpretation, and the `R5` sweep table
for the `(γ, σ, r_m)` sensitivity.

## References

- Vallis, G. K. (2021). Distilling the mechanism for the Madden–Julian
  Oscillation into a simple model. *Quart. J. Roy. Met. Soc.*, **147**,
  3032–3052.
- Vallis, G. K., and J. Penn (2020). Convectively coupled waves on a
  rotating equatorial beta-plane. *Quart. J. Roy. Met. Soc.*, **146**,
  2862–2878.

## License

MIT.
