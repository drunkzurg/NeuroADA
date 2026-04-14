# Guided bGPFA on Magnolia — Recall / “Bible”

This document is intended to be the *source of truth* for what the Magnolia runner does today, how its exported artifacts are structured, and how to tune the model/decoder knobs without cargo-culting.

**Scope (authoritative for this repo)**
- Pipeline behavior and parameter meanings are defined by [run_guided_bgpfa()](guidedBgpfa-hpc.py#L1017) and the config dataclasses [BgpfaConfig](guidedBgpfa-hpc.py#L85) / [DecoderConfig](guidedBgpfa-hpc.py#L118) in [guidedBgpfa-hpc.py](guidedBgpfa-hpc.py).
- Latent export consumption contract is defined by [load_latents_npz()](../masterDecoder.py#L663) and [validate_dataset()](../masterDecoder.py#L640) in [masterDecoder.py](../masterDecoder.py) (canonical loader/validator used by `latentDL.py`).

**Scope (mgplvm internals, limited but cited)**
- We do **not** re-derive mgplvm’s ELBO end-to-end here.
- We *do* document the specific mgplvm parameterizations that matter for interpreting this pipeline (GP posterior parameterization; GP_circ structure; Bvfa ARD/dim_scale/rel_scale initialization).
- Magnolia runs seen in this repo pin mgplvm-pytorch to commit:
	- `497eac61b39bbb8726b61633f6d0019fb7d21a28` (evidence: [runs-seen/44176/pip_freeze.txt](runs-seen/44176/pip_freeze.txt)).

---

## 0) One-page mental model (TL;DR)

The runner:
1. Reads a headerless neural CSV and converts it into a **trial tensor** $Y \in \mathbb{R}^{N\times C\times T}$ where:
	 - $N$ = number of selected trials
	 - $C$ = number of “complete” cells (see the *cell identity* semantics below)
	 - $T$ = time bins (50 ms bins; typically 100 bins; optionally sliced by `--tmin/--tmax`)
2. Fits an mgplvm linear GP latent variable model (a GPFA-like model) with:
	 - latent trajectories $Z_n(t) \in \mathbb{R}^d$ per trial $n$
	 - linear observation model (Bayesian variational factor analysis; “Bvfa”)
	 - Gaussian likelihood with per-cell noise $\sigma_i$ (estimated from the data, optionally within-behavior pooled)
3. During training, periodically computes a **monitoring-only** decoding score (AUROC) on **trajectory-property channels** derived from the top-3 ARD-ranked latents (distance/speed/accel/curvature/turn_angle/flatness).
4. Always trains to `max_steps` and exports:
	 - a checkpoint (`*_ckpt_export.pt`) and
	 - a latent NPZ (`*_latents.npz`) plus
	 - a `latentDL/` folder with AUC-over-training plots, mean±SEM plots, and sliding-window AUC curves.

Key “gotchas”:
- **Cell identity ignores `unit_id`**: cells are defined by *trial_num resets* in file order (see below). This is deliberate and required for these CSVs.
- GP lengthscale `ell0_bins` is in **bins**, not seconds (the GP sees an integer bin index grid `0..T-1` as time).
- “Guided” training is **not** early stopping and does **not** modify the objective: it’s logging/monitoring via a callback.

---

## 1) Pipeline walkthrough (in the exact order it runs)

The orchestration is implemented in [run_guided_bgpfa()](guidedBgpfa-hpc.py#L1017).

### 1.1 Run directory + metadata capture

- Run id selection:
	- prefers `$SLURM_JOB_ID` if set
	- else falls back to a timestamp string
	- implemented in [_default_run_id()](guidedBgpfa-hpc.py#L813) and [_resolve_run_paths()](guidedBgpfa-hpc.py#L999).

- Run artifacts go to:
	- `magnolia-hpc/runs/<run_id>/` by default
	- see [README.md](README.md) for the expected layout.

- Metadata capture:
	- `run_metadata.json` includes argv + full `asdict()` config + basic SLURM env.
	- `pip_freeze.txt` is best-effort `pip freeze` capture.
	- implemented in [_write_run_metadata()](guidedBgpfa-hpc.py#L834).

### 1.2 Tensor build (CSV → Y_trials)

For each `SubjectSpec`:
- [build_trial_range_tensor_for_subject()](guidedBgpfa-hpc.py#L207) reads CSV and produces:
	- `Y_trials` with shape `(n_trials, n_cells, T)`
	- labels and metadata: `press_mask`, `trial_type`, `behavior`, `trial_nums`, `rat_id`, `cell_ids`.

This stage is *where most “silent correctness” issues live*, because it encodes project-specific semantics.

### 1.3 Fit bGPFA (mgplvm)

[fit_bgpfa_guided()](guidedBgpfa-hpc.py#L338):
- estimates per-cell noise `sigma_cells` via `_estimate_sigma_from_trials()`
- constructs mgplvm objects:
	- Gaussian likelihood (`mgp.likelihoods.Gaussian`)
	- latent manifold (`mgp.manifolds.Euclid`)
	- GP variational distribution (`mgp.rdist.GP_circ`)
	- linear variational GPLVM model (`mgp.models.Lvgplvm`)
- runs **one call** to `mgp.crossval.train_model()` with a callback
	- the callback periodically extracts `mod.lat_dist.lat_mu`, derives property channels, and evaluates AUROC.
- after training, exports **the final model state at `max_steps`** (no early stop)
	- export reason is set to `"max_steps"` (see [fit_bgpfa_guided() max_steps export](guidedBgpfa-hpc.py#L612)).

### 1.4 Export (NPZ + latentDL-style directory)

[export_guided_outputs()](guidedBgpfa-hpc.py#L679) writes:
- `*_latents.npz` (core schema)
- `latentDL/<out_stem>/training/` AUC-over-steps plots
- `latentDL/<out_stem>/final/mean_curves/` mean±SEM plots
- `latentDL/<out_stem>/final/window_curves/` CSV+PNG sliding-window AUC curves

---

## 2) Data contract: CSV semantics → trial tensor semantics

### 2.1 CSV schema and time axis

The input CSV is **headerless** with per-row schema:

```
[rat_id, unit_id, trial_num, trial_type, behavior, bin_1, ..., bin_T]
```

- `trial_type`: 1 = DS+, 0 = DS-
- `behavior`: 1 = press, 0 = no-press
- bins are pre-binned and numeric (z-scored upstream)

Time axis is created as:

$$t_{\mathrm{sec}}[j] = \mathrm{TIME\_START\_SEC} + j\cdot \frac{\mathrm{BIN\_MS}}{1000}$$

with constants in [guidedBgpfa-hpc.py](guidedBgpfa-hpc.py):
- `BIN_MS = 50`
- `TIME_START_SEC = -1.0`

### 2.2 Rat selection

- If the CSV contains multiple rat IDs, `--rat-id` is required.
- The pipeline filters `df` to exactly one `rat_id` before tensor construction.

### 2.3 DS+/DS- selection changes what “trial range” means

The CLI provides `--trial-min/--trial-max` and `--ds-trial-type`.

Important subtlety (implemented directly in `build_trial_range_tensor_for_subject()`):
- DS filtering happens *before* selecting trials.
- The runner does **not** require every integer trial number in `[trial_min, trial_max]` to be present after DS filtering.
- Instead it defines the trial set as the trial numbers that actually remain after DS filtering.

### 2.4 Cell identity semantics (critical)

Cells are defined by file ordering, **not** by `unit_id`.

Rule implemented in `_assign_cell_ids_by_trial_resets()`:
- Sort rows by original index.
- Start a new cell whenever `trial_num` decreases compared to the previous row.

See: [_assign_cell_ids_by_trial_resets()](guidedBgpfa-hpc.py#L1181).

Intuition:
- These CSVs are often structured as “all trials for cell 0, then all trials for cell 1, …”.
- `unit_id` is not reliable as a stable unique key in this layout.

### 2.5 Completeness rule (selection bias warning)

After selecting the target trial numbers, the code keeps only cells that contain **all** selected trials.

Consequence:
- `n_cells` can drop sharply, especially if trial filtering is tight or the CSV has missing trials for some units.
- This is a *selection bias*: the model is fit only on “complete” cells.

### 2.6 Labels and consistency checks

Trial labels are treated as *trial-level* metadata.

For each included cell, the code checks that `behavior` and `trial_type` sequences match exactly across cells for the selected trial set.
If not, it raises (because you cannot build a consistent `press_mask`).

### 2.7 Time slicing happens after tensor construction

If `--tmin/--tmax` are provided, slicing is applied *after* stacking into `(n_trials, n_cells, T)`.
This preserves trial structure and avoids cell-specific time-window drift.

See: [_slice_time_window()](guidedBgpfa-hpc.py#L1193).

---

## 3) Model: generative story + how it maps to code

This runner implements a GPFA-like model: smooth latent trajectories drive neural activity through a linear observation model with Gaussian noise.

### 3.1 Symbols and shapes

- Trials: $n\in\{1,\dots,N\}$
- Cells/neurons: $i\in\{1,\dots,C\}$
- Time bins: $t\in\{1,\dots,T\}$
- Latent dimension: $k\in\{1,\dots,d\}$

- Observations: $y_{n,i}(t)$
- Latents: $z_{n,k}(t)$
- Loading matrix: $W \in \mathbb{R}^{C\times d}$
- Per-cell noise: $\sigma_i$

### 3.2 Canonical linear-Gaussian GPFA form (conceptual)

Latent prior (per trial, per latent dim):

$$z_{n,k}(\cdot) \sim \mathcal{GP}(0,\ k_{\ell_k}(\cdot,\cdot))$$

Observation model:

$$y_{n,i}(t) = \sum_{k=1}^d W_{i,k}\,z_{n,k}(t) + \epsilon_{n,i}(t),\qquad \epsilon_{n,i}(t)\sim\mathcal{N}(0,\sigma_i^2).$$

This is the conceptual model class (Yu et al., 2009; Rasmussen & Williams, 2006).

### 3.3 What the runner actually instantiates in mgplvm

In `fit_bgpfa_guided()` the code builds:

- **Likelihood**: `mgp.likelihoods.Gaussian(n_cells, sigma=..., learn_sigma=...)`
	- `sigma` is estimated per cell and optionally learnable.

- **Latent manifold**: `mgp.manifolds.Euclid(T, d_fit_eff)`
	- (Note: the runner clamps the requested `d_fit` to `d_fit_eff <= n_cells` before constructing the mgplvm model.)
	- time is treated as a 1D grid of length `T`.

- **Latent variational distribution**: `mgp.rdist.GP_circ(manif, T, n_trials, fit_ts, ell=ell0_bins)`
	- where `fit_ts` is an integer time grid of shape `(1, 1, T)` built from `np.arange(T)`.

- **Linear variational GPLVM**: `mgp.models.Lvgplvm(..., learn_scale=False, ard=cfg.ard, rel_scale=cfg.rho, Bayesian=True)`
	- `Bayesian=True` is the default in mgplvm’s `Lvgplvm` and is not overridden here.
	- With `Bayesian=True`, the observation model is `Bvfa` (mgplvm internals).

---

## 4) mgplvm internals you must know (pinned-commit contracts)

These are the specific upstream facts this pipeline relies on.

All citations here refer to mgplvm-pytorch at commit `497eac61b39bbb8726b61633f6d0019fb7d21a28`.

### 4.1 GPbase posterior parameterization (what `nu` and `scale` mean)

mgplvm’s `GPbase` documents:

> Our GP has prior $\mathcal{N}(0,K)$.
> We parameterize our posterior as $\mathcal{N}(K_2\,v,\ K_2\,I^2\,K_2)$ where $K_2K_2=K$ and $I(s)$ is an inner matrix.

Source:
- https://raw.githubusercontent.com/tachukao/mgplvm-pytorch/497eac61b39bbb8726b61633f6d0019fb7d21a28/mgplvm/rdist/GPbase.py

Also note the concrete implementation of the variational mean:

- `lat_mu` returns: “variational mean $\mu = K_{\text{half}}\ @\ \nu$”
- implemented with Toeplitz-structured matmul (`sym_toeplitz_matmul`).

Practical consequence in this repo:
- `mod.lat_dist.lat_mu` is what this runner exports as `lat_mu`.

### 4.2 GP_circ structure (why it’s fast)

`GP_circ` notes:

> We parameterize our posterior as $\mathcal{N}(K_2 v,\ K_2\,SCCS\,K_2)$ where $K_2@K_2 = K_{prior}$, $S$ is diagonal and $C$ is circulant.

Source:
- https://raw.githubusercontent.com/tachukao/mgplvm-pytorch/497eac61b39bbb8726b61633f6d0019fb7d21a28/mgplvm/rdist/GP_circ.py

Practical consequence:
- The posterior covariance is structured so `I_v()` can be done via FFT (`rfft/irfft`), enabling large `T` with acceptable speed.

### 4.3 Lvgplvm picks `Bvfa` when `Bayesian=True`

mgplvm’s `Lvgplvm` constructs the observation model as:

- if `Bayesian=True`: `obs = Bvfa(...)`
- else: `obs = vFa(...)`

Source:
- https://raw.githubusercontent.com/tachukao/mgplvm-pytorch/497eac61b39bbb8726b61633f6d0019fb7d21a28/mgplvm/models/lgplvm.py

Practical consequence:
- This repo’s model has a Bayesian variational linear mapping from latent trajectories to neural observations.

### 4.4 Bvfa: ARD, `dim_scale`, and how `rho` (rel_scale) enters

In `Bvfa` (and related code paths) the model scales latent inputs per dimension:

$$x \leftarrow \text{scale}\cdot \text{dim\_scale}\cdot x$$

Source snippet (see `predict()` in `Bvfa`):
- https://raw.githubusercontent.com/tachukao/mgplvm-pytorch/497eac61b39bbb8726b61633f6d0019fb7d21a28/mgplvm/models/bfa.py

Initialization behavior when `Y` is provided:
- mgplvm runs a sklearn `FactorAnalysis` to get a components matrix $C$ (loadings estimate).
- if `ard=True`, it initializes `_dim_scale` proportional to `rel_scale * mean(C^2, axis=0)^{1/2}`.

In this repo’s runner:
- `rho` in [guidedBgpfa-hpc.py](guidedBgpfa-hpc.py) is passed as `rel_scale=cfg.rho`.
- `learn_scale=False` is passed explicitly.

Practical consequence:
- `rho` mainly affects **initialization** of ARD scales (`dim_scale`) when ARD is enabled.
- ARD ordering is computed as `argsort(-mod.obs.dim_scale)`; larger `dim_scale` means “more relevant” for this implementation.

---

## 5) Training mechanics and “decoder guidance” (what it is / is not)

### 5.1 One call to `train_model` (optimizer state)

The runner calls `mgp.crossval.train_model(mod, data, train_ps)` **once**.

Reason (documented in code): repeated calls to `train_model` recreate a new Adam optimizer, resetting momentum/LR schedule.
So “chunked training” is *not equivalent* to one long run.

### 5.2 Guidance is monitoring-only

During training, a callback evaluates decoding every `steps_per_eval` steps (and at the final step), but it never returns `True` to stop training.

Concretely (code-backed):
- the callback explicitly never stops training (it always returns `False`) — see [_eval_cb()](guidedBgpfa-hpc.py#L507)
- export always reflects the final model state at `max_steps`, and `export_reason = "max_steps"` — see [fit_bgpfa_guided() export block](guidedBgpfa-hpc.py#L612)

### 5.3 Guidance decoder is intentionally cheaper by default

If `guidance_use_full_decoder=False`, the guidance callback uses a capped config:

- fewer CV splits (`n_splits` is capped to at most 3 for guidance)
- otherwise, guidance keeps the same property-channel definitions and uses a *fixed post window* (it does not run the sliding-window curves during training)

Final decoding in `export_guided_outputs()` uses the full `DecoderConfig`.

---

## 6) Noise model: what `sigma_cells` means and how it’s estimated

The Gaussian likelihood uses per-cell noise $\sigma_i$.

The runner estimates `sigma_cells` from trial-to-trial variability:

1) Compute per-cell, per-time-bin std across all trials:

$$\sigma_{i}(t) = \mathrm{std}_{n}(y_{n,i}(t)).$$

2) Optional within-behavior pooled variance (`sigma_within_behavior=True`):

Let press trials be group 1 and no-press trials be group 0. Compute per-bin variances $v_1(t), v_0(t)$ and pool:

$$v_{\mathrm{pool}}(t) = \frac{n_1\,v_1(t) + n_0\,v_0(t)}{n_1+n_0},\qquad \sigma_i(t)=\sqrt{v_{\mathrm{pool}}(t)}.$$

This prevents label-driven mean shifts (press vs no-press) from inflating noise estimates.

3) Aggregate across time into one scalar per cell:

- if `sigma_agg="mean"`: $\sigma_i = \mathrm{mean}_t\,\sigma_i(t)$
- else (`"rms"`): $\sigma_i = \sqrt{\mathrm{mean}_t\,\sigma_i(t)^2}$

4) Apply `sigma_scale` and a floor:

$$\sigma_i \leftarrow \max(\sigma_i\cdot \text{sigma\_scale},\ 10^{-3}).$$

Tuning consequence:
- Increasing `sigma_scale` makes the likelihood treat observations as noisier, usually encouraging smoother/less overfit latents.
- Decreasing it forces the model to explain more variance with latents (risking “wiggly” trajectories if the GP prior allows it).

---

## 7) ARD, dimensionality, and the “top-3” projection

### 7.1 Latent dimension `d_fit`

- The requested `d_fit` is clamped to `n_cells` (mgplvm BFA can error if `d_fit > n_cells`).

### 7.2 ARD ordering

When `ard=True`, the runner ranks dimensions by:

$$\text{order} = \mathrm{argsort}(-\text{dim\_scales})$$

where `dim_scales = mod.obs.dim_scale` from mgplvm.

Interpretation:
- This is a *relevance proxy* used by mgplvm’s ARD scaling.
- It is not a mathematically unique “importance” because scaling can couple to noise and kernel hyperparameters (identifiability).

### 7.3 Why top-3?

All “trajectory-property channels” in this pipeline are computed on a 3D embedding (for geometry: cross products, curvature, local planarity).

The 3D embedding is chosen as the top-3 ARD-ranked dimensions (with safe fallbacks if `d_fit < 3`).

---

## 8) Trajectory-property channels (what exactly gets decoded)

The function `_compute_property_channels_from_latents()` takes:
- `lat_mu` with shape `(n_trials, T, d_fit)`
- a chosen `dims=(d0,d1,d2)`
- `t_sec` time axis

It then:
1) Extracts a 3D trajectory per trial: $x_n(t) \in \mathbb{R}^3$
2) Baseline-centers each trial by subtracting its mean position over the baseline window (`t_sec <= baseline_tmax_sec`).

Let baseline-centered trajectory be $\tilde{x}_n(t)$.

The channels are rotation/translation invariant (by construction) and are returned as arrays `(n_trials, T)`.

### 8.1 distance

$$\mathrm{distance}_n(t) = \|\tilde{x}_n(t)\|_2.$$

### 8.2 speed and accel

Using `np.gradient` with respect to `t_sec` when available:

$$v_n(t) = \frac{d\tilde{x}_n}{dt},\qquad a_n(t)=\frac{dv_n}{dt}.$$

$$\mathrm{speed}_n(t)=\|v_n(t)\|_2,\qquad \mathrm{accel}_n(t)=\|a_n(t)\|_2.$$

### 8.3 curvature

Curvature magnitude (3D):

$$\kappa_n(t) = \frac{\|v_n(t)\times a_n(t)\|_2}{\max(\|v_n(t)\|_2,\varepsilon)^3}$$

with `eps` from `DecoderConfig`.

### 8.4 turn_angle

Turn severity is the angle between consecutive velocity vectors:

$$\theta_n(t)=\arccos\left(\frac{v_n(t)\cdot v_n(t-1)}{\max(\|v_n(t)\|\,\|v_n(t-1)\|,\varepsilon)}\right).$$

### 8.5 flatness

Flatness is computed over a centered sliding window of length `flatness_win_bins`.

For each window, compute the covariance of points in that window and its eigenvalues $\lambda_1\le\lambda_2\le\lambda_3$.

Define “thickness fraction” as:

$$\mathrm{thickness} = \frac{\lambda_1}{\lambda_1+\lambda_2+\lambda_3}$$

and flatness score:

$$\mathrm{flatness} = 1 - \mathrm{thickness}.$$

This is rotation-invariant and close to 1 when points lie near a plane.

---

## 9) Decoding methodology (training monitor + final window curves)

The decoder is intentionally simple and low-overfitting.

### 9.1 Monitoring decoder (during training)

For each property channel $x_n(t)$:
1) Restrict to the **post window** (`t_sec >= post_tmin_sec`).
2) Aggregate across time into a single scalar feature:
	 - `win_agg="mean"`: feature = mean over post window
	 - `win_agg="max"`: feature = max over post window
3) Run stratified K-fold cross validation with the configured `n_splits`.

	(Implementation detail: feasibility is checked once up-front in [run_guided_bgpfa()](guidedBgpfa-hpc.py#L1085) via [_decoder_cv_feasible()](guidedBgpfa-hpc.py#L904). If stratified K-fold can’t be constructed with the configured `n_splits`, guidance is disabled and the run proceeds without decoder monitoring.)
4) Fit a 1D regularized LDA on each train fold and score with AUROC.

AUROC is computed via the rank statistic (no sklearn) (Fawcett, 2006).

The monitoring “score” is the mean AUROC across properties.

### 9.2 Final sliding-window AUC curves (after training)

After training, the exporter additionally computes AUC as a function of window position and window length:

- window lengths: `L = min_window_bins .. max_window_bins` (step `len_step_bins`)
- window start step: `start_step_bins`

For each window $[t_0,t_1)$, aggregate as mean/max over that window and compute K-fold AUROC.

Outputs:
- CSV files (`__win_curve__...csv`) with window endpoints and AUC
- PNG plots (`__win_curve__...png`)

---

## 10) Output artifacts and file formats

Run root (default): `magnolia-hpc/runs/<run_id>/`.

### 10.1 Consolidated training log

- `guidedBgpfalogs.txt` is append-only.
- Each callback evaluation logs one row per property:
	- `run   eval   steps   prop   auc   dims`

### 10.2 Exported checkpoint

- Stored under `checkpoints/` as `*_ckpt_export.pt`.
- Payload includes:
	- `state_dict`
	- init metadata (n_cells, T, d_fit, ell0_bins, rho, ard, learn_sigma)
	- `sigma_cells`
	- full `BgpfaConfig` serialized via `asdict(cfg)`

### 10.3 Latents NPZ contract

The runner writes `*_latents.npz` with at least:

- `lat_mu`: `(n_trials, T, d_lat)` float
- `order`: `(d_fit,)` int (ARD-ranked indices)
- `t_sec`: `(T,)` float
- `trial_nums`: `(n_trials,)` int
- `press_mask`: `(n_trials,)` bool

Optional fields (may be present):
- `trial_type`: `(n_trials,)` int
- `behavior`: `(n_trials,)` int (supported by [load_latents_npz()](../masterDecoder.py#L663), but not currently exported by this runner)
- `condition`: scalar string
- `rat_id`: scalar int
- `rat_id_trials`: `(n_trials,)` int (supported by [load_latents_npz()](../masterDecoder.py#L663), but not currently exported by this runner)
- `cell_ids`: `(n_cells,)` int
- `sigma_cells`: `(n_cells,)` float
- `sigma_scale`: scalar float
- `sigma_within_behavior`: scalar bool
- `sigma_mode`: scalar string

Model metadata:
- `export_guided_outputs()` currently writes per-key fields prefixed with `model_...` (e.g. `model_d_fit`, `model_guided_history_steps`, etc.).

- **Note:** the canonical loader [load_latents_npz()](../masterDecoder.py#L663) does not currently rehydrate these `model_*` keys into `LatentsDataset.model_info`; it only looks for a `model_info` object dict or legacy `info_*` keys.
	- If you need the full training-history arrays, load the NPZ with `np.load(..., allow_pickle=True)` and inspect `data.files` for `model_*` keys.
	- Backward-compat note: [load_latents_npz()](../masterDecoder.py#L663) also supports a legacy `sigma_cells_scaled` key and can invert `sigma_scale` to recover unscaled `sigma_cells` when possible.

Validation:
- [masterDecoder.validate_dataset()](../masterDecoder.py) checks that the required arrays align with `lat_mu`’s trial dimension.

### 10.4 latentDL directory

Under `latentDL/<out_stem>/`:
- `training/`:
	- `__train_auc__<property>.png` for each property
- `final/mean_curves/`:
	- `__mean_sem__<property>.png`
- `final/window_curves/`:
	- `__win_curve__<property>__L<bins>.csv` and `.png` for each window length

---

## 11) Parameter interaction guide (tuning bible)

This section is designed to answer: “If I change X, what will break, and how do I recognize it?”

### 11.1 bGPFA / mgplvm parameters (`BgpfaConfig`)

| Parameter | Affects | If too small | If too large | Notes / mitigations |
|---|---|---|---|---|
| `d_fit` | latent capacity | underfit, weak decoding, overly smooth trajectories | overfit/unstable ARD; slower; identifiability issues; top-3 unstable | clamped to `n_cells`; use ARD and inspect dim_scales stability |
| `ell0_bins` | GP smoothness prior (in **bins**) | wiggly trajectories (if posterior allows), noisy property derivatives | overly smooth, blurs short events; decoding may flatten | GP sees `fit_ts = arange(T)`; convert desired seconds to bins: $\ell_{bins}=\ell_{sec}/0.05$ |
| `rho` | ARD scale initialization (`rel_scale`) | dim_scales init too small; slow ARD separation early | dim_scales init too big; ARD may dominate early scaling | in this runner `learn_scale=False`; `rho` mainly changes init for `dim_scale` when ARD is on |
| `max_steps` | optimization budget | under-converged ELBO/latents | more time; diminishing returns | runner always exports the final step (`"max_steps"`) |
| `n_mc` | Monte Carlo variance in ELBO | noisy gradients; unstable training curves | slower; but smoother optimization | increase when loss/latents are jittery |
| `lrate` | optimizer step size | very slow; stuck in poor init | divergence/NaNs; unstable ARD ordering | if unstable, lower; if slow but stable, increase slightly |
| `ard` | ARD dim_scale learning | top-3 dims arbitrary; properties may be unreliable | (no “too large” per se) | keep on unless you have a reason to fix dims |
| `learn_sigma` | whether likelihood noise is learned | fixed noise may miscalibrate fit | can absorb structure into noise; can destabilize identifiability | start with `False` (current default); only enable if sigma estimate is clearly wrong |
| `sigma_within_behavior` | sigma estimate bias | if False and press/no-press means differ: sigma inflated | if True but one class tiny: pooling may be noisy | use True unless label counts are very imbalanced |
| `sigma_scale` | global noise scaling | overfit risk; noisy derivative channels | underfit risk; flat channels | tune jointly with `ell0_bins` |
| `sigma_agg` | sigma time aggregation | `mean` may underestimate short high-variance epochs | `rms` emphasizes spikes/epochs | `rms` is safer if there are transient bursts |
| `steps_per_eval` | guidance logging cadence | sparse monitoring; harder to diagnose | heavy callback overhead | use larger cadence for large N/T |
| `guidance_use_full_decoder` | training-time decode cost | cheaper monitoring may be noisier (fewer folds) | higher callback cost (mostly via larger `n_splits`); still uses a fixed post window during training (no sliding-window curves in the callback) | keep False unless you need closer match to final decoder settings |

### 11.2 Decoder parameters (`DecoderConfig`)

| Parameter | Affects | Typical failure mode | Mitigation |
|---|---|---|---|
| `properties` | which channels are computed | runtime increases with more channels | drop expensive channels (flatness) during iteration |
| `baseline_tmax_sec` | baseline centering window | wrong centering → inflated distance/speed | align baseline to pre-event period |
| `post_tmin_sec` | post window start | includes baseline bins → dilutes effect | increase to exclude baseline |
| `flatness_win_bins` | flatness locality | too small: noisy eigenvalues | too large: smears local planar changes |
| `min_window_bins/max_window_bins` | final window curve lengths | windows too short: noisy AUC | too long: washed-out AUC | pick based on event duration |
| `win_agg` | feature aggregation | `mean` misses brief peaks | `max` is sensitive to noise spikes | start with `mean` unless effect is brief |
| `n_splits` | CV stability | too few: high variance | infeasible with small class (guidance disabled; final window curves may be empty/NaN) | not adaptive; reduce `n_splits` or increase per-class trial counts |
| `lda_reg` | LDA regularization | too small: singular covariance | too large: underfit | in 1D this is usually not very sensitive |
| `seed` | CV determinism | none | set for reproducible curves |
| `n_jobs` | parallelism | too high: CPU contention | too low: slow exports | keep `None` unless you’re CPU-bound |

### 11.3 Couplings you should actually think about

- `ell0_bins` ↔ `sigma_scale`:
	- smaller `ell0_bins` allows faster latent changes; if `sigma_scale` is also small, the model may fit noise-like wiggles.
	- larger `sigma_scale` + moderate `ell0_bins` tends to yield smoother, more stable geometry features.

- `d_fit`/`ard` ↔ “top-3” stability:
	- if ARD scales are unstable across steps, your derived 3D geometry can change meaning over training.
	- watch `dim_scales` (exported) and whether the top-3 indices settle.

- Guidance runtime ↔ evaluation richness:
	- `steps_per_eval` and `guidance_use_full_decoder` dominate callback cost.
	- keep guidance cheap; rely on final window curves for the full story.

---

## 12) Failure modes and diagnostics

### 12.1 Hard failures (exceptions)

- “CSV contains multiple rat_id values” → set `--rat-id`.
- “No trials after DS_TRIAL_TYPE filtering” → check `--ds-trial-type`.
- “No trials present in requested trial range after filtering” → your trial range doesn’t intersect the remaining DS-filtered trials.
- “No complete cells…” → completeness rule removed all cells; widen trial window or inspect missing trials.
- “behavior labels differ across cells…” → CSV labeling is inconsistent across cells for the same trial_num range.
- “Need >=2 samples per class …” → decoding skipped; class imbalance too severe.

### 12.2 Soft failures (runs complete but results are misleading)

- Top-3 dims unstable across training → geometry channels inconsistent.
- Flatness noisy → increase `flatness_win_bins` or drop the channel.
- AUC ~0.5 for all properties → either the effect isn’t in the latents, or baseline/post windows are poorly chosen, or sigma/ell are mis-tuned.

### 12.3 Reproducibility surfaces

- `run_metadata.json` captures argv + config + environment snapshots.
- `pip_freeze.txt` captures the Python environment (including the mgplvm commit in VCS installs).
- `DecoderConfig.seed` controls CV shuffles; mgplvm/torch randomness is not fully controlled here unless you set global seeds externally.

---

## 13) References

- Yu, B. M., Cunningham, J. P., Santhanam, G., Ryu, S. I., Shenoy, K. V., & Sahani, M. (2009). Gaussian-process factor analysis for low-dimensional single-trial analysis of neural population activity.
- Rasmussen, C. E., & Williams, C. K. I. (2006). Gaussian Processes for Machine Learning.
- Tipping, M. E., & Bishop, C. M. (1999). Probabilistic principal component analysis.
- Cunningham, J. P., & Yu, B. M. (2014). Dimensionality reduction for large-scale neural recordings.
- Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems. (LDA)
- Fawcett, T. (2006). An introduction to ROC analysis.

