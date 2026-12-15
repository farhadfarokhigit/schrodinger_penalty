# Schrödinger's Penalty

Code accompanying the paper modeling the spatial distribution of football
(soccer) penalty-kick placement as the ground state of a Schrödinger-like
equation on the goal rectangle. The kicker's target density is treated as
`\xi(x, z) = u(x, z)^2`, where `u` minimizes an effective potential that trades
off a physical "cost" term (the minimum kinetic energy needed to reach a given
target) against a "keeper" term (a soft Gaussian-like penalty for aiming too
close to where the keeper is expected to cover).

Data: real penalty kicks from [StatsBomb's open data](https://github.com/statsbomb/open-data).

## Pipeline

The code runs in two phases: **data preparation** (network-dependent, run
once) and **modeling** (offline, run as needed).

### 1. Data preparation

| Script                  | Purpose |
| ----------------------- | ------- |
| `01_fetch_penalties.py` | Downloads every competition/season StatsBomb has released, walks every match's event log, and extracts all penalty-kick shot events (in-game spot-kicks and shootouts). Saves raw records to `penalties_raw.json`. Requires internet access to `github.com` / `raw.githubusercontent.com`. Processes ~3,900 matches; takes several minutes. Deliberately rate-limited (small thread pool, retries with backoff) to avoid hammering GitHub's servers. Retains the shot `duration`, `body_part`, `technique` and `statsbomb_xg`, and the competition/season/gender metadata, and prints a sample-composition summary. |
| `02_build_data_xz.py`   | Converts `penalties_raw.json` into the `(N, 2)` array of **on-target** `(x, z)` shot locations, in metres, used by every fit downstream. Converts StatsBomb's yard-based pitch coordinates to metres, corrects endpoints recorded before the goal plane (see [below](#endpoint-correction)), and filters out shots that missed the goal frame entirely (execution errors, not chosen targets). Saves `data_xz.npy` and `data_xz_meta.json`. Also reports the recovered launch velocities as a check on the `duration` field. No network needed. |
| `03_speed_vs_target.py` | Tests whether the kicker's forward speed depends on the target, i.e. whether the physical cost term describes an actual decision. Prints Pearson correlations only; writes nothing. |

Run these once, in order:

```bash
python 01_fetch_penalties.py     # -> penalties_raw.json
python 02_build_data_xz.py       # -> data_xz.npy, data_xz_meta.json
python 03_speed_vs_target.py     # -> printed output only
```

### Endpoint correction

StatsBomb's `end_location` is `[x_goalline, y_lateral, z_height]`. The first
component equals the goal line (120) only when the ball reached the goal
plane; for saved attempts it is instead the point at which the goalkeeper
contacted the ball. In the current data, 267 of 282 saves stop a mean 0.80 m
short of the plane — 21% of the on-target sample measuring a different
physical quantity from the rest.

`02_build_data_xz.py` reconstructs those trajectories and propagates them to
the goal plane. The penalty spot, the endpoint and the recorded flight time
determine the initial velocity in closed form under the same drag-free
kinematics used in the paper,

```
v_y = (x1 - x0)/t,   v_x = (y1 - y0)/t,   v_z = (z1 + g t²/2)/t
```

in the paper's notation, where `v_y` is the forward speed toward the goal
(StatsBomb's first coordinate is the pitch axis, which is the paper's `y`).
The ball reaches the plane at `t_g = (120 - x0)/v_y`. The lateral
crossing point needs no flight time at all, since horizontal motion is
uniform; time enters only through the height, and the lateral correction is
the larger of the two (mean 0.174 m against roughly 0.03 m).

Records that cannot be reconstructed — missing or zero `duration`, or an
implied speed outside `MIN_VY` to `MAX_VY` — are dropped rather than patched
with an assumed speed, and are counted in the script's output. Attempts recorded as striking the frame (`Post`) are held out, since the
endpoint is the point of contact rather than a free-flight endpoint.

Simply dropping intercepted records would discard 21% of the sample and
condition it on the goalkeeper having failed to intercept, since keepers reach
central attempts more often (such records average 2.22 m lateral displacement
against 2.49 m for those retained). Propagating them avoids that selection
effect.

`data_xz_meta.json` carries the player and match id for each retained row, in
the same order as `data_xz.npy`, for cluster-robust resampling.

### 2. Modeling

| Script                             | Purpose |
| ---------------------------------- | ------- |
| `fit_and_visualize_pdf.py`         | Main fit. Solves for the ground state of `-∇²u + (1/4)V u = (1/4)κu` on the goal rectangle `[-3.66, 3.66] × [0, 2.44]` m via finite differences (Dirichlet at the posts/crossbar, Neumann at the ground), fits `(bx, bz, x0, z0)` jointly by maximum likelihood with `a` held fixed, reports parameter estimates with finite-difference-Hessian standard errors, and saves a 2×2 PDF figure (`fig_fit.pdf`): observed density, fitted density, lateral marginal, and height marginal. |
| `fit_and_visualize_pdf_entropy.py` | Maximum-entropy variant of the main fit (see [below](#maximum-entropy-comparison) for details). Same `V(x,z)`, same fixed `a=1`, same `(bx, bz, x0, z0)` fit by maximum likelihood — but the target density is derived by minimizing a combination of negative Shannon entropy and `⟨V⟩` instead of Fisher information and `⟨V⟩`, giving the closed-form Gibbs density `ξ(x,z) ∝ exp(-V(x,z))` in place of the Schrödinger ground state. Saves the matching 2×2 figure `fig_fit_entropy.pdf`, then refits with `a` free as well (the entropy model's most favourable setting) and prints the result. |
| `compare_terms.py`                 | Model-comparison table. Fits three nested specifications by negative log-likelihood: (1) the full model with `a` fixed and `(bx, bz, x0, z0)` free, (2) physics-only (`bx = bz = 0`, only `a` free), (3) keeper-only (`a = 0`, `(bx, bz, x0, z0)` free). All fits enforce `a, bx, bz ≥ 0` as bounds, since these are meant to be non-negative by construction. Reports `-log L`, AIC and BIC for each. |
| `check_likelihood.py`              | Checks the main fit for local minima and describes the likelihood's shape: refits from 10 random starting points, computes the Hessian at the optimum with step sizes matched to each parameter, and saves one-dimensional likelihood slices through the optimum (`fig_likelihood_slices.pdf`). |
| `robustness.py`                    | Robustness checks: 20 random 50/50 splits, fitting both models on one half and scoring them on the other (results in `robustness_splits.csv`), plus a refit of the Schrödinger model on only the penalties recorded at the goal plane (excluding reconstructed saved shots). Takes several minutes; prints progress after each split. |

All five take `data_xz.npy` as input:

```bash
python fit_and_visualize_pdf.py
python fit_and_visualize_pdf_entropy.py
python compare_terms.py
python check_likelihood.py
python robustness.py
```

### Maximum-entropy comparison

`fit_and_visualize_pdf_entropy.py` is a deliberate structural twin of
`fit_and_visualize_pdf.py`, built to isolate the effect of one modeling
choice: how the target density `ξ(x,z)` is derived from the potential
`V(x,z) = a·U_phys(x,z) − bx(x−x0)² − bz(z−z0)²`.

- **Schrödinger version:** `ξ = u²`, where `u` minimizes a combination of
  Fisher information and `⟨V⟩` — the ground state of a Schrödinger-like
  equation, solved by finite differences with Dirichlet boundary
  conditions at the posts/crossbar (`u = 0` there) and a Neumann condition
  at the ground.
- **Entropy version:** `ξ` minimizes a combination of negative Shannon
  entropy and `⟨V⟩` instead of Fisher information and `⟨V⟩`. This has a
  closed-form solution, the Gibbs/Boltzmann density `ξ(x,z) ∝ exp(-V(x,z))`,
  normalized directly over the goal-rectangle grid — no PDE solve, and no
  Dirichlet condition, so the density need not vanish at the posts/crossbar.

Both are fit with `a` fixed at 1 and `(bx, bz, x0, z0)` free, so the two
`-log L` values are directly comparable (same free-parameter count, same
fixed `a`). On the project's real penalty data, the Schrödinger version
fits noticeably better than the entropy version, suggesting the two-lobed
placement pattern is captured more naturally by penalizing spread via Fisher
information than via entropy.

**Why `a` is fixed at 1 in both models.** `a` is not identifiable, and the
reason is structural rather than numerical. Because the penalty distance `d`
greatly exceeds the goal dimensions, the square root in `U_phys` is quadratic
in `(x, z)` to within a fraction of a percent:

```
U_phys = (mg/2)[√(d² + x² + z²) + z]
       ≈ mgd/2 + (mg/4d)x² + (mg/4d)z² + (mg/2)z
```

Every term on the right lies in the span of the keeper terms
`−bx(x−x0)² − bz(z−z0)²`, which spans `{1, x, x², z, z²}`. Any change in `a`
can therefore be absorbed by `bx → bx − a·mg/4d`, `bz → bz − a·mg/4d`, with
`x0` and `z0` shifted to match the linear coefficients, leaving `V` and hence
`ξ` unchanged. No amount of additional data resolves this.

`a` also plays the role of an inverse temperature in the entropy version's
Gibbs form (`exp(-V/T)` with `T=1` is exactly `exp(-V)` when `a` absorbs the
`1/T` factor), so fixing `a=1` is equivalent to fixing that temperature. The
empirical behaviour matches the analysis above:

- In the **entropy** model, freeing `a` drives `bz` to exactly 0, at which
  point `z0` has no effect on the likelihood and is left completely
  unconstrained (different starting points converge to wildly different
  `z0` at identical `-log L`).
- In the **Schrödinger** model, freeing `a` does not converge at all — the
  optimizer drifts along an unbounded ridge, with `a`, `bx`, and `bz`
  climbing together while the likelihood barely improves (well under 1%
  over the fixed-`a=1` fit).

Fixing `a=1` in both models keeps the parameter count matched, keeps the
nested-model comparisons in `compare_terms.py` interpretable, and costs
essentially nothing in fit quality.

`03_speed_vs_target.py` provides the complementary empirical check: the
forward speed `v_y`, the only free variable in the energy minimization, is
essentially independent of where the kicker aims. So the physical cost term
is neither separately identifiable nor descriptive of an actual decision.

**Numerical note.** Because `-bx(x−x0)²` and `-bz(z−z0)²` are unbounded
below away from `(x0, z0)`, and the entropy version has no boundary
condition to contain that growth, `bx`/`bz` above roughly single digits
can push nearly all of `exp(-V)`'s probability mass to the domain edges,
flattening the likelihood surface. `B_BOUNDS` is therefore set tighter in
`fit_and_visualize_pdf_entropy.py` (`(0, 15)`) than in the Schrödinger
version's `compare_terms.py` (`(0, 200)`).

## Requirements

```
numpy
scipy
pandas
matplotlib
```

No API keys are required; `01_fetch_penalties.py` uses StatsBomb's public
open-data repository directly.

## Repository structure

```
.
├── 01_fetch_penalties.py       # Stage 1: scrape StatsBomb open data (network)
├── 02_build_data_xz.py         # Stage 2: endpoint correction + on-target (x,z) array
├── 03_speed_vs_target.py       # Stage 3: does forward speed depend on the target?
├── fit_and_visualize_pdf.py    # main joint fit + figures (Schrödinger / Fisher-information)
├── fit_and_visualize_pdf_entropy.py  # maximum-entropy variant of the main fit
├── compare_terms.py            # nested-model comparison table
├── check_likelihood.py         # multi-start and likelihood-shape checks
├── robustness.py               # 50/50 split and reconstruction checks
├── penalties_raw.json          # generated by stage 1
├── data_xz.npy                 # generated by stage 2
├── data_xz_meta.json           # generated by stage 2 (player/match ids, row-aligned)
├── fig_fit.pdf                 # generated by fit_and_visualize_pdf.py
├── fig_fit_entropy.pdf         # generated by fit_and_visualize_pdf_entropy.py
├── fig_likelihood_slices.pdf   # generated by check_likelihood.py
└── robustness_splits.csv       # generated by robustness.py
```

## Citation

If you use this code, please cite the accompanying paper. *(Add full
citation/BibTeX here once available.)*
