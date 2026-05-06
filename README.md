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

![Stage-3 moving moist Gill response](docs/figures/exp3_state_movie.gif)

*Stage 3 (`exp3_long_R5_maxsmooth`, $\gamma = 0.8$, $r_m = 0.05$, $\sigma = 1$):
the prescribed-shape latent-heating region (cross) follows the diagnosed
condensation centroid; the depression of $h$ (cool colours) and the
$-\nabla\!\cdot\!\mathbf{u}$ maximum translate coherently eastward.*

## What it reproduces

| Stage | experiment                         | reference                    | result in this code                                |
| ----- | ---------------------------------- | ---------------------------- | -------------------------------------------------- |
| 1     | Dry Gill response                  | V21 Fig. 2a / V20 Fig. 3a    | Kelvin lobe + two off-equatorial Rossby gyres; centroid of $-h$ shifts $\sim\!1.2\,L_d$ east of the heat source |
| 2     | Moisture as passive tracer         | V21 §4.1, Fig. 3, Fig. 4(b)  | Eastward $-\nabla\!\cdot\!(\mathbf{u}q)$ offset reproduced; widening the source to $\sigma_x \approx 2\,L_d$ and reducing damping to $r \approx 0.05$ recovers V21's "$\sim\!1\,L_d$" shift |
| 3     | §6.2 moving latent heater          | V21 §6.2                     | Coherent eastward translation; propagation speed $\sim\!0.10$–$0.25\,c$ across the $(\gamma, r_m, \sigma)$ sweep, bracketing V21's $\sim\!0.18\,c$ |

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
`figures/<exp_name>/` (both gitignored). The figure set includes:

- per-snapshot 2D state plots (`state_*.png`),
- the equatorial-slice final state (`equatorial_slice_final.png`),
- a Hovmöller of $h(x,\,y\!=\!0,\,t)$ (`hovmoller_h_eq.png`),
- a centroid-tracking plot showing the centres of $-h$, $C$, the moving
  heater $Q_L$, and the $-\nabla\!\cdot\!\mathbf{u}$ / $-\nabla\!\cdot\!(\mathbf{u}q)$
  argmax (`center_track.png`),
- and a state-evolution GIF with the divergence-max markers overlaid
  (`gif/state_movie_divmax.gif`, capped at ~200 frames).

To reproduce the published-figure analogues:

```sh
python scripts/plot_v21_fig2.py        # Vallis 2021 Fig. 2 reproduction
python scripts/plot_v21_fig4.py        # Vallis 2021 Fig. 4(b) reproduction
python scripts/plot_v21_fig5.py        # Vallis 2021 Fig. 5 reproduction
python scripts/plot_v20_fig3.py        # Vallis & Penn 2020 Fig. 3
python scripts/plot_v20_fig4.py        # Vallis & Penn 2020 Fig. 4
```

The Stage-3 propagation-speed sensitivity sweep (varying $\gamma$, $r_m$,
$\sigma$) is driven by Slurm via `jobs/submit_R5_param_sweep.sh` and analyzed
with `scripts/analyze_R5_param_sweep.py`.

## Equations solved

### Nondimensional form (used in the code)

Vallis (2021) §3, scaled with $L_d = \sqrt{c/(2\beta)}$,
$T_0 = 1/\sqrt{2c\beta}$, velocity $c = \sqrt{gH}$. In code units $c = 1$ and
$\beta = 1/2$:

$$
\begin{aligned}
u_t -  f\,v &= -h_x - r_m\,u, \\
v_t +  f\,u &= -h_y - r_m\,v, \\
h_t + (u_x + v_y) &= -\,h/\tau_{\rm rad} \;+\; Q_{\rm ext} \;+\; Q_L, \\
q_t + (q\,u)_x + (q\,v)_y &= E - C.
\end{aligned}
$$

Closures:

$$
\begin{aligned}
f      &= \beta\,y, \qquad \beta = \tfrac{1}{2},\\
q_s    &= q_0\,\exp(-\alpha\,h),                       &&\text{(V21 Eq. 3)}\\
C      &= \max(q - q_s,\,0)\,/\,\tau_c,                &&\text{(V21 Eq. 2; }\tau_c\!\to\!0\text{ = saturation cap)}\\
E      &= C_q\,\max(q_g - q,\,0),                      &&\text{(V21 Eq. 4)}\\
Q_R    &= -\,h/\tau_{\rm rad},                         &&\text{(V20 §2.2)}\\
Q_L    &= -\,\gamma\,C.                                &&\text{(off in Stage 1/2; prescribed Gaussian moving heater in Stage 3)}
\end{aligned}
$$

Sign convention follows V20 §2.2: in the baroclinic-mode interpretation $h$
is the lower-tropospheric height and $h/H \sim -\,\delta T/T_0$, so positive
heating drives $h$ *down*. Users specify forcing in the natural
"positive-heating" convention; the negative sign is applied internally.

### Typical dimensional values (V20 §2.2 / §4.2.2)

| symbol            | value                                  | source / note                          |
| ----------------- | -------------------------------------- | -------------------------------------- |
| $g$               | $10\;\text{m s}^{-2}$                  | V20 §2.2                               |
| $H$               | $30\;\text{m}$                         | V20 §2.2                               |
| $\beta$           | $2 \times 10^{-11}\;\text{m}^{-1}\text{s}^{-1}$ | V20 §4.2.2                    |
| $\gamma$          | $15\;\text{m}$                         | V20 §4.2.2                             |
| $\tau_{\rm rad}$  | $2\;\text{days}$                       | V20 §4.2.2                             |
| $C_q$             | $0.08\;\text{day}^{-1}$                | V20 §4.2.2 (called $\lambda$)          |
| $q_0 = q_g$       | $1$ (marginally saturated)             | V20 §3                                 |
| $\alpha$          | $60$ (with $h$ dimensional)            | V20 §3.1                               |

Derived scales:

$$
c = \sqrt{gH} \approx 17.3\;\text{m s}^{-1},\qquad
L_d = \sqrt{c/(2\beta)} \approx 660\;\text{km},\qquad
T_0 = 1/\sqrt{2c\beta} \approx 7.5\;\text{hours}.
$$

So **1 nondimensional time unit ≈ 7.5 h** and **1 length unit ≈ 660 km**, e.g.
the Stage-3 long run extends to $T = 200\,T_0 \approx 62\,\text{days}$ over a
zonal channel of $40\,L_d \approx 26{,}000\,\text{km}$ (roughly the equatorial
circumference of the Earth, $\approx 40{,}000\,\text{km}$, mapped onto the
finite Vallis channel).

Default parameter values and source citations are in
[`betaplane_swe/config.py`](betaplane_swe/config.py).

## Stage 3 — selected results

`exp3_long_R5_maxsmooth_sigma1_gamma0p8_r0p05` ($\gamma = 0.8$, $r_m = 0.05$,
$\sigma = 1\,L_d$, $T_{\rm end} = 200\,T_0 \approx 62$ d):

<p align="center">
  <img src="docs/figures/exp3_center_track.png" alt="Centre tracks for Stage 3 long run" width="48%">
  <img src="docs/figures/exp3_v21_fig5_moist.png" alt="Reproduction of V21 Fig. 5 (moist) for Stage 3" width="48%">
</p>

*Left:* tracks of the prescribed-heater centroid, the depression $-h$, and the
condensation centroid — all three propagate eastward together.
*Right:* moist-Gill structure at a representative time, in the V21 Fig. 5
layout (height with wind quivers, condensation $C$, divergence
$-\nabla\!\cdot\!\mathbf{u}$, moisture flux convergence
$-\nabla\!\cdot\!(\mathbf{u}q)$).

## Numerical method

- 2nd-order centred differences for $h$-gradients and the divergence.
- Periodic in $x$ (via `np.roll`); meridional walls with $v = 0$ Dirichlet
  and $u_y = h_y = q_y = 0$ Neumann (row-copy enforcement after each step).
- Outer 12% of $y$ on each side is a sponge layer (raised-cosine ramp,
  max relaxation rate $1/T_0$) that relaxes $u, v, h_{\rm anom}$ to zero and
  $q$ to $q_g$.
- Moisture: 1st-order flux-form donor-cell upwind — positivity-preserving
  and conservative.
- Time integration: AB3 with Euler / AB2 startup.
- Optional weak $\nu_q\,\nabla^2 q$ smoothing (off by default).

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
├── docs/figures/              README assets (committed)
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

V21 reports an eastward propagation speed of $\sim\!0.18\,c$ for the
moving-heater experiment. The $(\gamma, r_m, \sigma)$ sweep
(`scripts/analyze_R5_param_sweep.py`) recovers a propagation speed of
**$\sim\!0.10$–$0.25\,c$** across the explored parameter range, with V21's
$0.18\,c$ landing near the middle. Larger $\gamma$ and weaker damping give
faster propagation; smaller $\sigma$ (sharper heater) does the same. The
$\tau_c\!\to\!0$ instantaneous-saturation cap suppresses the eastward
overshoot of $q-q_s$ that V21 §6.2 invokes for propagation, so the slower end
of the range corresponds to that limit; finite $\tau_c$ pushes the speed
toward the upper end. See [`PLAN.md`](PLAN.md) for the full $\tau_c$ and
$(\gamma, \sigma, r_m)$ sweep tables.

## References

- Vallis, G. K. (2021). Distilling the mechanism for the Madden–Julian
  Oscillation into a simple model. *Quart. J. Roy. Met. Soc.*, **147**,
  3032–3052.
- Vallis, G. K., and J. Penn (2020). Convectively coupled waves on a
  rotating equatorial beta-plane. *Quart. J. Roy. Met. Soc.*, **146**,
  2862–2878.

## License

MIT.
