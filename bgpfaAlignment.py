"""bgpfaAlignment.py

Phase 1 (raw activity):
- Choose a RAT_ID at the top.
- For that rat, average extinction trials 50–100 per cell (pre-smoothing).
- Save a black/white heatmap with epoch markers to csv_out/bgpfa/.

Run:
  python bgpfaAlignment.py path\to\file.csv
"""

from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# mgplvm-pytorch (Bayesian GPFA)
import torch
import mgplvm as mgp
import time


# -------------------- User parameters --------------------

RAT_ID = 10  # which rat_id to analyze

# Extinction trials (inclusive)
TRIAL_MIN = 50  # first trial_num to include (inclusive)
TRIAL_MAX = 150  # last trial_num to include (inclusive)

# Which trials to include by trial_type column:
# - "plus":  DS+ only (trial_type == 1)
# - "minus": DS- only (trial_type == 0)
# - "both":  include both DS+ and DS- trials
DS_TRIAL_TYPE = "plus"

# Data bins: 100 bins spanning -1..4 seconds (50 ms per bin)
BIN_MS = 50  # ms per time bin

# Absolute time of bin_1 in seconds relative to cue onset.
# (This project uses -1..4s with 100 bins by default.)
TIME_START_SEC = -1.0

# Optional: restrict the GPFA fit to a time window (seconds from cue onset).
# Examples:
# - Fit only baseline+early cue: FIT_TMIN_SEC=-1.0; FIT_TMAX_SEC=0.5
# - Fit only cue period:        FIT_TMIN_SEC=0.0;  FIT_TMAX_SEC=3.0
# Set either one to None to disable windowing.
# FIT_TMIN_SEC: float | None = None
FIT_TMIN_SEC= -1
FIT_TMAX_SEC= 3.5

# How to collapse trial-to-trial spread into a per-cell sigma for Gaussian likelihood.
# - "mean": mean over time of std(trials)
# - "rms":  sqrt(mean over time of var(trials))
SIGMA_AGG = "rms"

# If True, estimate sigma from within-condition variability (press vs no-press)
# and pool them, to avoid decision-related mean differences inflating sigma.
SIGMA_WITHIN_CONDITION = True  # estimate sigma within press/no-press then pool

# Optional hybrid sigma: make baseline (-1..0s) noise common across conditions,
# but estimate post-baseline noise from within-condition variability.
# This can reduce apparent baseline differences driven by label imbalance.
SIGMA_HYBRID_BASELINE_COMMON = True  # baseline (-1..0s) sigma pooled across all trials

# Smoothness/overfitting knob: scale the fixed Gaussian sigma passed to the model.
# Larger values encourage smoother latents (less bending) but can underfit.
SIGMA_SCALE = 1  # global multiplier on fixed sigma (bigger => smoother latents)

# bGPFA fit parameters (mgplvm)
DO_FIT_BGPFA = True  # if True, fit mgplvm model after saving heatmaps
D_FIT = 5  # number of latent dimensions to fit
ELL0_BINS = 200 / BIN_MS  # initial GP lengthscale, ~200 ms expressed in bins
RHO = 2.0  # ARD relative scale (mgplvm rel_scale)
MAX_STEPS = 3000  # training iterations
N_MC = 50  # Monte Carlo samples per step
LRATE = 3.0e-2  # optimizer learning rate
PRINT_EVERY = 100  # callback print cadence

# Early stopping (training halts when all 3 criteria stabilize):
# 1) ELBO change small
# 2) top latent log s_d stable
# 3) reconstruction error stable (we use per-point negative log-likelihood = -lik)
EARLY_STOP = True
ES_MIN_STEPS = 800  # don't early-stop before this many iterations
ES_CHECK_EVERY = 50  # evaluate stability every N iters
ES_WINDOW = 10  # number of evaluations in the rolling window
ES_EVAL_N_MC = 10  # MC samples used for the early-stop metrics (smaller=faster)
ES_ELBO_RTOL = 2e-3  # relative tolerance for ELBO stability
ES_ELBO_ATOL = 1e-4  # absolute tolerance for ELBO stability
ES_TOP_SD_ATOL = 2e-3  # absolute tolerance for top log s_d stability
ES_RECON_RTOL = 2e-3  # relative tolerance for recon (NLL) stability
ES_RECON_ATOL = 1e-4  # absolute tolerance for recon (NLL) stability

# Optional: show an interactive 3D latent trajectory (top-3 ARD dims)
# Opens a pop-up window after the 2D PNG has been saved.
SHOW_3D_WIDGET = True  # if True, open an interactive 3D matplotlib window

# If True, baseline-center press and no-press trajectories using a single shared
# baseline anchor (computed from all trials), rather than centering each condition
# by its own baseline mean.
CENTER_BASELINE_SHARED = True

# Decision axis settings (press vs no-press)
# This is computed from inferred latents after fitting and used to rotate the 3D view.
DO_DECISION_AXIS = False  # if True, compute an LDA-like axis separating press vs no-press
DECISION_AXIS_EPOCH = "ToneR"  # epoch to learn the axis from: Baseline, ToneR, ToneS, Lever, Full
DECISION_AXIS_RIDGE = 1e-2  # ridge (lambda) added to covariance for stability


def load_df(csv_path: Path) -> pd.DataFrame:
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	cols = [
		"rat_id",
		"unit_id",
		"trial_num",
		"trial_type",  # 1=DS+, 0=DS−
		"behavior",
	] + bin_cols
	return pd.read_csv(csv_path, header=None, names=cols)


def filter_by_trial_type(df: pd.DataFrame) -> pd.DataFrame:
	"""Filter rows according to DS_TRIAL_TYPE."""
	mode = str(DS_TRIAL_TYPE).strip().lower()
	if mode in {"plus", "ds+", "+", "1"}:
		return df[df["trial_type"] == 1]
	if mode in {"minus", "ds-", "-", "0"}:
		return df[df["trial_type"] == 0]
	if mode in {"both", "all", "either"}:
		return df
	raise ValueError(f"Unknown DS_TRIAL_TYPE={DS_TRIAL_TYPE!r}; expected 'plus', 'minus', or 'both'.")


def assign_cell_ids(df: pd.DataFrame) -> pd.DataFrame:
	# Each 1–150 block per rat is treated as a distinct cell.
	df = df.sort_index().copy()
	df["cell_id"] = 0
	for rat, grp in df.groupby("rat_id"):
		idx = grp.index
		starts = (grp["trial_num"] == 1).astype(int)
		df.loc[idx, "cell_id"] = starts.cumsum()
	return df


def time_axis() -> np.ndarray:
	# -1..4 seconds inclusive of bins (100 bins, 50 ms), 20 bins for -1 to 0 
	return np.arange(100) * (BIN_MS / 1000.0) + float(TIME_START_SEC)


def epoch_markers_seconds() -> list[float]:
	# Established epochs in this project:
	# Baseline: -1..0
	# ToneR: 0..0.4
	# ToneS: 0.5..3.0
	# Lever: 3.0..3.4
	# Analysis domain often shown to 3.5
	return [0.0, 0.4, 0.5, 3.0, 3.4, 3.5, 3.5, 4.0]


def compute_rat_extinction_mean(df: pd.DataFrame, rat_id: int) -> np.ndarray:
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	use = df[(df["rat_id"] == rat_id) & (df["trial_num"] >= TRIAL_MIN) & (df["trial_num"] <= TRIAL_MAX)].copy()
	use = filter_by_trial_type(use)
	if use.empty:
		return np.zeros((0, 100), dtype=float)
	# Average per cell across the selected trials, keeping raw values.
	mat = use.groupby(["rat_id", "cell_id"])[bin_cols].mean()
	return mat.to_numpy(dtype=float)


def build_trial_tensor(
	df: pd.DataFrame,
	rat_id: int,
	trial_min: int,
	trial_max: int,
	) -> tuple[np.ndarray, list[int], list[int], np.ndarray]:
	"""Return Y with shape (n_trials, n_cells, 100) for extinction trials.

	We prefer a complete rectangular tensor with no NaNs for mgplvm.
	Strategy:
	- Try to keep only cells that have all desired trials (trial_min..trial_max).
	- If that yields no cells, fall back to the intersection of trials available across cells.
	"""
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	use = df[(df["rat_id"] == rat_id) & (df["trial_num"] >= trial_min) & (df["trial_num"] <= trial_max)].copy()
	use = filter_by_trial_type(use)
	if use.empty:
		return np.zeros((0, 0, 100), dtype=float), [], [], np.zeros((0,), dtype=bool)

	# Trial-level decision label (press vs no-press).
	# We assume behavior is constant across rows for the same trial_num.
	trial_behavior = use.groupby("trial_num")["behavior"].max()
	press_by_trial = {int(tn): bool(v > 0) for tn, v in trial_behavior.items()}

	desired_trials = list(range(trial_min, trial_max + 1))

	# rows should be unique per (cell_id, trial_num); if not, average duplicates
	grp = use.groupby(["cell_id", "trial_num"], sort=True)[bin_cols].mean()

	# cells with complete coverage of desired trials
	trial_counts = grp.reset_index().groupby("cell_id")["trial_num"].nunique()
	complete_cells = sorted([int(cid) for cid, k in trial_counts.items() if int(k) == len(desired_trials)])

	if complete_cells:
		cell_ids = complete_cells
		trial_nums = desired_trials
		mat = grp.unstack("trial_num").reindex(cell_ids)
		# mat is (n_cells, 100) with columns as MultiIndex (bin, trial)
		Y_cells_trials = np.stack([
			mat.xs(tn, axis=1, level=1).to_numpy(dtype=float) for tn in trial_nums
		], axis=0)  # (n_trials, n_cells, 100)
		press_mask = np.array([press_by_trial.get(int(tn), False) for tn in trial_nums], dtype=bool)
		return Y_cells_trials, trial_nums, cell_ids, press_mask

	# Fallback: intersection of trials across all available cells
	all_cells = sorted([int(x) for x in grp.index.get_level_values(0).unique()])
	per_cell_trials = grp.reset_index().groupby("cell_id")["trial_num"].apply(lambda s: set(int(x) for x in s.values))
	common_trials = set(desired_trials)
	for s in per_cell_trials.values:
		common_trials &= s
	trial_nums = sorted(common_trials)
	if not trial_nums or not all_cells:
		return np.zeros((0, 0, 100), dtype=float), [], [], np.zeros((0,), dtype=bool)

	cell_ids = all_cells
	mat = grp.unstack("trial_num").reindex(cell_ids)
	Y_cells_trials = np.stack([
		mat.xs(tn, axis=1, level=1).to_numpy(dtype=float) for tn in trial_nums
	], axis=0)
	press_mask = np.array([press_by_trial.get(int(tn), False) for tn in trial_nums], dtype=bool)
	return Y_cells_trials, trial_nums, cell_ids, press_mask


def estimate_sigma_from_trials(
	Y_trials: np.ndarray,
	press_mask: np.ndarray | None = None,
	time_start_sec: float = TIME_START_SEC,
) -> tuple[np.ndarray, np.ndarray]:
	"""Estimate per-cell sigma from trial-to-trial variability.

	Parameters
	----------
	Y_trials : (n_trials, n_cells, 100)

	Returns
	-------
	sigma_cells : (n_cells,) aggregated sigma per cell
	sigma_t : (n_cells, 100) std across trials per time bin
	"""
	if Y_trials.ndim != 3 or Y_trials.shape[0] < 2 or Y_trials.shape[1] == 0:
		return np.zeros((0,), dtype=float), np.zeros((0, 100), dtype=float)

	# Default: overall variability across all trials.
	sigma_t_all = np.std(Y_trials, axis=0, ddof=0)  # (n_cells, T)
	sigma_t = sigma_t_all

	# Optional: pool within-condition (press/no-press) variability.
	if SIGMA_WITHIN_CONDITION and press_mask is not None and press_mask.shape[0] == Y_trials.shape[0]:
		m1 = press_mask.astype(bool)
		m0 = ~m1
		if int(m1.sum()) >= 2 and int(m0.sum()) >= 2:
			Y1 = Y_trials[m1, ...]
			Y0 = Y_trials[m0, ...]
			# population variances (ddof=0) per cell/time
			v1 = np.var(Y1, axis=0, ddof=0)
			v0 = np.var(Y0, axis=0, ddof=0)
			n1 = float(Y1.shape[0])
			n0 = float(Y0.shape[0])
			vpool = (n1 * v1 + n0 * v0) / (n1 + n0)
			sigma_t_within = np.sqrt(vpool)
			sigma_t = sigma_t_within

			# Optional hybrid: baseline noise pooled across all trials, post-baseline within-condition.
			if SIGMA_HYBRID_BASELINE_COMMON:
				_, _, T = Y_trials.shape
				t_sec = float(time_start_sec) + np.arange(T) * (BIN_MS / 1000.0)
				base_mask = t_sec < 0.0
				if int(base_mask.sum()) >= 1:
					sigma_t[:, base_mask] = sigma_t_all[:, base_mask]
	if SIGMA_AGG == "mean":
		sigma_cells = sigma_t.mean(axis=1)
	else:
		sigma_cells = np.sqrt((sigma_t ** 2).mean(axis=1))
	return sigma_cells.astype(float), sigma_t.astype(float)


def save_raw_activity_heatmap(csv_path: Path, rat_id: int):
	df = load_df(csv_path)
	df = assign_cell_ids(df)

	Y = compute_rat_extinction_mean(df, rat_id)
	if Y.shape[0] == 0:
		print(f"No rows found for rat {rat_id} in trials {TRIAL_MIN}..{TRIAL_MAX}.")
		return

	# Plot (Greys like the MIT example)
	t = time_axis()
	vmin = float(np.quantile(Y, 0.01))
	vmax = float(np.quantile(Y, 0.99))

	fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
	ax.imshow(
		Y,
		cmap="Greys",
		aspect="auto",
		interpolation="nearest",
		vmin=vmin,
		vmax=vmax,
		extent=[float(t[0]), float(t[-1]), 1, Y.shape[0]],
		origin="lower",
	)

	# Epoch markers (use white lines, consistent with existing heatmap style)
	for x in epoch_markers_seconds():
		ax.axvline(x, color="white", linewidth=0.6)

	ax.set_title(f"Raw activity (rat {rat_id}) extinction trials {TRIAL_MIN}–{TRIAL_MAX}")
	ax.set_xlabel("time (s) from cue onset")
	ax.set_ylabel("cells")
	# Keep the image clean (literature-style raster): no ticks
	ax.set_xticks([])
	ax.set_yticks([])
	for side in ["top", "right"]:
		ax.spines[side].set_visible(False)

	out_dir = csv_path.parent / "bgpfa"
	out_dir.mkdir(parents=True, exist_ok=True)
	out_path = out_dir / f"{csv_path.stem}_rat{rat_id}_raw_activity.png"
	fig.savefig(out_path, dpi=200)
	print("saved:", out_path)
	plt.close(fig)

	# Build trial tensor and estimate sigma for later Gaussian likelihood modeling
	Y_trials, trial_nums, cell_ids, press_mask = build_trial_tensor(df, rat_id, TRIAL_MIN, TRIAL_MAX)
	if Y_trials.shape[0] >= 2 and Y_trials.shape[1] >= 1:
		sigma_cells, sigma_t = estimate_sigma_from_trials(Y_trials, press_mask=press_mask, time_start_sec=TIME_START_SEC)
		print(
			f"extinction tensor ({DS_TRIAL_TYPE}): trials {len(trial_nums)}, cells {len(cell_ids)}, shape {tuple(Y_trials.shape)}"
		)
		if len(trial_nums) > 0:
			print(f"press trials: {int(press_mask.sum())}, no-press trials: {int((~press_mask).sum())}")
		print(
			"sigma (trial-to-trial) per cell:",
			f"mean {float(np.mean(sigma_cells)):.3f}",
			f"sd {float(np.std(sigma_cells, ddof=0)):.3f}",
			f"min {float(np.min(sigma_cells)):.3f}",
			f"max {float(np.max(sigma_cells)):.3f}",
			f"(agg={SIGMA_AGG}, within_condition={SIGMA_WITHIN_CONDITION})",
		)

		# Save sigma heatmap (spread across trials)
		vmin_s = float(np.quantile(sigma_t, 0.01))
		vmax_s = float(np.quantile(sigma_t, 0.99))
		fig_s, ax_s = plt.subplots(figsize=(7, 5), constrained_layout=True)
		ax_s.imshow(
			sigma_t,
			cmap="Greys",
			aspect="auto",
			interpolation="nearest",
			vmin=vmin_s,
			vmax=vmax_s,
			extent=[float(t[0]), float(t[-1]), 1, sigma_t.shape[0]],
			origin="lower",
		)
		for x in epoch_markers_seconds():
			ax_s.axvline(x, color="white", linewidth=0.6)
		ax_s.set_title(f"Trial-to-trial spread σ(t) (rat {rat_id}) trials {TRIAL_MIN}–{TRIAL_MAX}")
		ax_s.set_xlabel("time (s) from cue onset")
		ax_s.set_ylabel("cells")
		ax_s.set_xticks([])
		ax_s.set_yticks([])
		for side in ["top", "right"]:
			ax_s.spines[side].set_visible(False)
		out_path_s = out_dir / f"{csv_path.stem}_rat{rat_id}_sigma_heatmap.png"
		fig_s.savefig(out_path_s, dpi=200)
		print("saved:", out_path_s)
		plt.close(fig_s)

		if DO_FIT_BGPFA:
			# Optional fit-time windowing: slice the tensor (and re-estimate sigma) for the fit.
			Y_fit = Y_trials
			fit_time_start_sec = float(TIME_START_SEC)
			if FIT_TMIN_SEC is not None or FIT_TMAX_SEC is not None:
				Tfull = int(Y_trials.shape[-1])
				t_full = float(TIME_START_SEC) + np.arange(Tfull) * (BIN_MS / 1000.0)
				tmin = float(FIT_TMIN_SEC) if FIT_TMIN_SEC is not None else float(t_full[0])
				tmax = float(FIT_TMAX_SEC) if FIT_TMAX_SEC is not None else float(t_full[-1])
				idx = np.where((t_full >= tmin) & (t_full <= tmax))[0]
				if idx.size >= 2:
					Y_fit = Y_trials[:, :, idx]
					fit_time_start_sec = float(t_full[int(idx[0])])
					print(f"fit window: {tmin:.3f}..{tmax:.3f}s -> bins {int(idx[0])}..{int(idx[-1])} (T={int(len(idx))})")
				else:
					print("fit window requested but too few bins matched; fitting full window instead.")

			sigma_cells_fit, _ = estimate_sigma_from_trials(
				Y_fit,
				press_mask=press_mask,
				time_start_sec=fit_time_start_sec,
			)
			fit_bgpfa_and_plots(
				Y_trials=Y_fit,
				sigma_cells=sigma_cells_fit,
				press_mask=press_mask,
				out_dir=out_dir,
				stem=f"{csv_path.stem}_rat{rat_id}",
				time_start_sec=fit_time_start_sec,
			)
	else:
		print("extinction tensor: insufficient data to estimate sigma (need >=2 trials and >=1 cell).")


def fit_bgpfa_and_plots(
	Y_trials: np.ndarray,
	sigma_cells: np.ndarray,
	press_mask: np.ndarray,
	out_dir: Path,
	stem: str,
	time_start_sec: float = TIME_START_SEC,
):
	"""Fit mgplvm bGPFA (Gaussian likelihood) and save MIT-style diagnostic plots."""
	device = mgp.utils.get_device()
	ntrials, n, T = Y_trials.shape
	print(f"fitting bGPFA: device {device}, trials {ntrials}, cells {n}, T {T}, d_fit {D_FIT}")

	data = torch.tensor(Y_trials, dtype=torch.get_default_dtype()).to(device)
	ts = np.arange(T)
	fit_ts = torch.tensor(ts, dtype=torch.get_default_dtype())[None, None, :].to(device)

	# Likelihood: Gaussian because bins are z-scores.
	sig = np.maximum(sigma_cells.astype(float) * float(SIGMA_SCALE), 1e-3)
	lik = mgp.likelihoods.Gaussian(n, sigma=torch.tensor(sig, dtype=torch.get_default_dtype()), learn_sigma=False)

	manif = mgp.manifolds.Euclid(T, D_FIT)
	var_dist = mgp.rdist.GP_circ(manif, T, ntrials, fit_ts, _scale=1, ell=ELL0_BINS)
	lprior = mgp.lpriors.Null(manif)

	mod = mgp.models.Lvgplvm(
		n,
		T,
		D_FIT,
		ntrials,
		var_dist,
		lprior,
		lik,
		Y=Y_trials,
		learn_scale=False,
		ard=True,
		rel_scale=RHO,
	).to(device)

	# Train
	t0 = time.time()

	def _stable_window(vals: deque[float], *, rtol: float, atol: float) -> bool:
		if len(vals) < int(ES_WINDOW):
			return False
		arr = np.asarray(list(vals), dtype=float)
		span = float(np.max(arr) - np.min(arr))
		ref = float(np.mean(np.abs(arr)))
		ref = max(ref, 1.0)
		return span <= max(float(atol), float(rtol) * ref)

	_hist_elbo = deque(maxlen=int(ES_WINDOW))
	_hist_top_sd = deque(maxlen=int(ES_WINDOW))
	_hist_recon = deque(maxlen=int(ES_WINDOW))

	def cb(mod_cb, i, loss):
		if i % PRINT_EVERY == 0:
			sd = np.log(mod_cb.obs.dim_scale.detach().cpu().numpy().flatten())
			print(
				"iter:",
				i,
				"time:",
				f"{round(time.time() - t0)}s",
				"log scales:",
				np.round(sd[np.argsort(-sd)], 2),
			)

		# Early stopping: evaluate (elbo, top log s_d, recon error) on a rolling window.
		if not EARLY_STOP:
			return
		if i < int(ES_MIN_STEPS):
			return
		if i % int(ES_CHECK_EVERY) != 0:
			return

		try:
			with torch.no_grad():
				lik, kl = mod_cb.forward(data, n_mc=int(ES_EVAL_N_MC))
				den = float(ntrials * n * T)
				elbo_pt = float((lik - kl).detach().cpu().item()) / den
				recon_nll_pt = float((-lik).detach().cpu().item()) / den
				sd_all = np.log(mod_cb.obs.dim_scale.detach().cpu().numpy().flatten())
				top_sd = float(np.max(sd_all))
			_hist_elbo.append(elbo_pt)
			_hist_top_sd.append(top_sd)
			_hist_recon.append(recon_nll_pt)
		except Exception:
			return

		elbo_ok = _stable_window(_hist_elbo, rtol=float(ES_ELBO_RTOL), atol=float(ES_ELBO_ATOL))
		sd_ok = _stable_window(_hist_top_sd, rtol=0.0, atol=float(ES_TOP_SD_ATOL))
		rec_ok = _stable_window(_hist_recon, rtol=float(ES_RECON_RTOL), atol=float(ES_RECON_ATOL))
		if elbo_ok and sd_ok and rec_ok:
			print(
				"early stop:",
				f"iter {i}",
				f"elbo/pt span {float(np.ptp(_hist_elbo)):.3g}",
				f"top log s_d span {float(np.ptp(_hist_top_sd)):.3g}",
				f"recon NLL/pt span {float(np.ptp(_hist_recon)):.3g}",
			)
			raise StopIteration

	train_ps = mgp.crossval.training_params(
		max_steps=MAX_STEPS,
		n_mc=N_MC,
		lrate=LRATE,
		callback=cb,
		print_every=np.nan,
	)
	try:
		_ = mgp.crossval.train_model(mod, data, train_ps)
	except StopIteration:
		pass
	print(f"done fitting in {time.time() - t0:.1f}s")

	# Learned GP timescales (ell) per latent dimension (in ms), sorted by ARD scale
	try:
		ell_bins = mod.lat_dist.ell.detach().cpu().numpy().flatten()  # (d_fit,)
		# We'll sort this later once we compute the dim_scale order
	except Exception:
		ell_bins = None

	# MIT-style: informative vs discarded dimensions
	dim_scales = mod.obs.dim_scale.detach().cpu().numpy().flatten()
	dim_scales = np.log(dim_scales)
	try:
		nus = np.sqrt(np.mean(mod.lat_dist.nu.detach().cpu().numpy() ** 2, axis=(0, -1)))
	except Exception:
		# Fallback: use latent posterior mean magnitude if 'nu' is unavailable
		lat_mu = mod.lat_dist.lat_mu.detach().cpu().numpy()  # (ntrials, T, d_fit)
		nus = np.sqrt(np.mean(lat_mu ** 2, axis=(0, 1)))

	fig1, ax1 = plt.subplots(figsize=(6, 5), constrained_layout=True)
	ax1.scatter(dim_scales, nus, c="#111111", marker="x", s=80)
	ax1.set_xlabel(r"$\log\, s_d$")
	ax1.set_ylabel("latent mean scale")
	ax1.spines["top"].set_visible(False)
	ax1.spines["right"].set_visible(False)
	out1 = out_dir / f"{stem}_bgpfa_dim_scales.png"
	fig1.savefig(out1, dpi=200)
	print("saved:", out1)
	plt.close(fig1)

	# Extract inferred latents for all trials and sort by ARD scales
	lat_mu_all = mod.lat_dist.lat_mu.detach().cpu().numpy()  # (ntrials, T, d_fit)
	# MIT-style: 2D latent trajectory for two most informative dimensions (use trial 0, as before)
	X = lat_mu_all[0, ...]  # (T, d_fit)
	order = np.argsort(-dim_scales)
	X = X[..., order]

	if ell_bins is not None:
		taus_ms = ell_bins[order] * BIN_MS
		print("learned timescales (ms):", np.round(taus_ms).astype(int))

	# Time axis for this fit window
	t_sec = float(time_start_sec) + np.arange(T) * (BIN_MS / 1000.0)
	# Plot only up to 3.5s if the fit window extends that far.
	tplot = np.where(t_sec <= 4)[0]
	base_idx = np.where((t_sec >= -1.0) & (t_sec < 0.0))[0]
	def epoch_mask(name: str) -> np.ndarray:
		name_l = str(name).lower()
		if name_l == "baseline":
			return (t_sec >= -1.0) & (t_sec < 0.0)
		if name_l == "toner":
			return (t_sec >= 0.0) & (t_sec <= 0.4)
		if name_l == "tones":
			return (t_sec >= 0.5) & (t_sec <= 3.0)
		if name_l == "lever":
			return (t_sec >= 3.0) & (t_sec <= 3.4)
		return (t_sec >= -1.0) & (t_sec <= 3.5)

	def auroc_from_samples(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
		n_pos = int(len(x_pos))
		n_neg = int(len(x_neg))
		if n_pos == 0 or n_neg == 0:
			return 0.5
		vals = np.concatenate([x_pos, x_neg])
		labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
		sort_idx = np.argsort(vals, kind="mergesort")
		sorted_vals = vals[sort_idx]
		ranks = np.zeros_like(vals, dtype=float)
		i = 0
		while i < len(vals):
			j = i
			while j + 1 < len(vals) and sorted_vals[j + 1] == sorted_vals[i]:
				j += 1
			r = (i + 1 + j + 1) / 2.0
			ranks[sort_idx[i:j + 1]] = r
			i = j + 1
		pos_ranks = ranks[labels == 1].sum()
		U = pos_ranks - n_pos * (n_pos + 1) / 2.0
		auc = U / (n_pos * n_neg)
		return float(auc)
	def center_with_anchor(mu: np.ndarray | None, anchor: np.ndarray | None) -> np.ndarray | None:
		if mu is None or mu.shape[0] == 0:
			return mu
		if anchor is None:
			return mu
		anchor_arr = np.asarray(anchor)
		anchor_arr = np.squeeze(anchor_arr)
		if anchor_arr.ndim == 1:
			anchor_arr = anchor_arr[None, :]
		return mu - anchor_arr
	def anchor_from_mu(mu: np.ndarray | None) -> np.ndarray | None:
		if mu is None or mu.shape[0] == 0:
			return None
		if base_idx.size == 0:
			return None
		return mu[base_idx, :].mean(axis=0, keepdims=True)

	# Condition mean trajectories in the shared latent space (optional)
	press_mask_b = press_mask.astype(bool) if press_mask is not None else None
	mu_press_c = None
	mu_nopress_c = None
	mu_sorted = None
	if press_mask_b is not None and press_mask_b.shape[0] == lat_mu_all.shape[0]:
		mu_sorted = lat_mu_all[..., order]  # (ntrials, T, d_fit)
		shared_anchor = None
		if CENTER_BASELINE_SHARED and base_idx.size > 0:
			shared_anchor = mu_sorted[:, base_idx, :].mean(axis=(0, 1), keepdims=False)[None, :]  # (1, d_fit)
		if int(press_mask_b.sum()) >= 1:
			mu_press = mu_sorted[press_mask_b, :, :].mean(axis=0)  # (T, d_fit)
			anchor = shared_anchor if shared_anchor is not None else anchor_from_mu(mu_press)
			mu_press_c = center_with_anchor(mu_press, anchor)
		if int((~press_mask_b).sum()) >= 1:
			mu_nopress = mu_sorted[~press_mask_b, :, :].mean(axis=0)
			anchor = shared_anchor if shared_anchor is not None else anchor_from_mu(mu_nopress)
			mu_nopress_c = center_with_anchor(mu_nopress, anchor)

	# Compute a decision axis in latent space (press vs no-press) and save diagnostics.
	dec_u = None
	dec_b = 0.0
	if DO_DECISION_AXIS and mu_sorted is not None and press_mask_b is not None:
		ep = epoch_mask(DECISION_AXIS_EPOCH)
		if int(ep.sum()) >= 1 and int(press_mask_b.sum()) >= 2 and int((~press_mask_b).sum()) >= 2:
			F = mu_sorted[:, ep, :].mean(axis=1)  # (ntrials, d_fit)
			F1 = F[press_mask_b, :]
			F0 = F[~press_mask_b, :]
			m1 = F1.mean(axis=0)
			m0 = F0.mean(axis=0)
			Xc = F - F.mean(axis=0, keepdims=True)
			S = (Xc.T @ Xc) / max(float(Xc.shape[0] - 1), 1.0)
			S = S + float(DECISION_AXIS_RIDGE) * np.eye(S.shape[0])
			try:
				w = np.linalg.solve(S, (m1 - m0))
			except np.linalg.LinAlgError:
				w = (m1 - m0)
			wn = float(np.linalg.norm(w))
			if wn > 0:
				dec_u = (w / wn).astype(float)
				dec_b = float(-0.5 * (m1 + m0).dot(dec_u))

	if dec_u is not None and mu_sorted is not None and press_mask_b is not None:
		proj = mu_sorted @ dec_u  # (ntrials, T)
		p1 = proj[press_mask_b, :]
		p0 = proj[~press_mask_b, :]
		mu1 = p1.mean(axis=0)
		mu0 = p0.mean(axis=0)
		auc_t = np.full((T,), 0.5, dtype=float)
		for ti in range(T):
			auc_t[ti] = auroc_from_samples(p1[:, ti], p0[:, ti])
		figd, (axd1, axd2) = plt.subplots(2, 1, figsize=(7, 6), constrained_layout=True, sharex=True)
		axd1.plot(t_sec[tplot], mu1[tplot], color="green", lw=1.8, label="press")
		axd1.plot(t_sec[tplot], mu0[tplot], color="magenta", lw=1.8, label="no-press")
		axd1.axhline(dec_b, color="#777777", lw=1.0, linestyle="--")
		axd1.set_ylabel("decision-axis projection")
		axd1.legend(frameon=False)
		axd1.spines["top"].set_visible(False)
		axd1.spines["right"].set_visible(False)
		axd2.plot(t_sec[tplot], auc_t[tplot], color="#111111", lw=1.6)
		axd2.axhline(0.5, color="#999999", lw=1.0)
		axd2.set_ylim(0.0, 1.0)
		axd2.set_xlabel("time (s) from cue onset")
		axd2.set_ylabel("auROC")
		axd2.spines["top"].set_visible(False)
		axd2.spines["right"].set_visible(False)
		outd = out_dir / f"{stem}_bgpfa_decision_axis.png"
		figd.savefig(outd, dpi=200)
		print("saved:", outd)
		plt.close(figd)

	# Also save a 2D latent plot: decision axis (x) vs latent dim 1 (y)
	# using condition mean trajectories when available.
	if dec_u is not None and mu_press_c is not None and mu_nopress_c is not None:
		Pdec = (mu_press_c @ dec_u).astype(float)  # (T,)
		Ndec = (mu_nopress_c @ dec_u).astype(float)
		Plat1 = mu_press_c[:, 0].astype(float)
		Nlat1 = mu_nopress_c[:, 0].astype(float)
		figx, axx = plt.subplots(figsize=(6, 5), constrained_layout=True)
		axx.scatter(Pdec[tplot], Plat1[tplot], c=tplot, cmap="coolwarm", s=50, edgecolors="none")
		axx.scatter(Ndec[tplot], Nlat1[tplot], c=tplot, cmap="coolwarm", s=50, edgecolors="none")
		axx.plot(Pdec[tplot], Plat1[tplot], color="green", linewidth=1.6, alpha=0.95)
		axx.plot(Ndec[tplot], Nlat1[tplot], color="magenta", linewidth=1.6, alpha=0.95)
		# Decision boundary in decision-axis coordinate
		axx.axvline(dec_b, color="#777777", lw=1.0, linestyle="--")
		for idx in tplot:
			axx.annotate(
				f"{t_sec[idx]:.2f}",
				(Pdec[idx], Plat1[idx]),
				textcoords="offset points",
				xytext=(2, 2),
				ha="left",
				va="bottom",
				fontsize=6,
				color="#111111",
				alpha=0.75,
			)
		axx.set_xlabel("decision axis")
		axx.set_ylabel("latent dim 1")
		axx.set_xticks([])
		axx.set_yticks([])
		axx.spines["top"].set_visible(False)
		axx.spines["right"].set_visible(False)
		outx = out_dir / f"{stem}_bgpfa_decision_vs_lat1.png"
		figx.savefig(outx, dpi=200)
		print("saved:", outx)
		plt.close(figx)
	fig2, ax2 = plt.subplots(figsize=(6, 5), constrained_layout=True)
	if mu_press_c is None and mu_nopress_c is None:
		ax2.scatter(X[tplot, 0], X[tplot, 1], c=tplot, cmap="coolwarm", s=50, edgecolors="none")
		# Tiny timestamp label on every dot
		for idx in tplot:
			ax2.annotate(
				f"{t_sec[idx]:.2f}",
				(X[idx, 0], X[idx, 1]),
				textcoords="offset points",
				xytext=(2, 2),
				ha="left",
				va="bottom",
				fontsize=6,
				color="#111111",
				alpha=0.9,
			)
	else:
		# Overlay condition mean trajectories; keep dot colors time-coded for both.
		# If a decision axis is available, use: X = decision axis, Y = latent dim 1.
		use_decision_xy = (dec_u is not None)
		if use_decision_xy:
			P_x = (mu_press_c @ dec_u) if mu_press_c is not None else None
			P_y = mu_press_c[:, 0] if mu_press_c is not None else None
			N_x = (mu_nopress_c @ dec_u) if mu_nopress_c is not None else None
			N_y = mu_nopress_c[:, 0] if mu_nopress_c is not None else None
		else:
			P_x = mu_press_c[:, 0] if mu_press_c is not None else None
			P_y = mu_press_c[:, 1] if mu_press_c is not None else None
			N_x = mu_nopress_c[:, 0] if mu_nopress_c is not None else None
			N_y = mu_nopress_c[:, 1] if mu_nopress_c is not None else None

		if mu_press_c is not None:
			ax2.scatter(P_x[tplot], P_y[tplot], c=tplot, cmap="coolwarm", s=50, edgecolors="none")
			ax2.plot(P_x[tplot], P_y[tplot], color="green", linewidth=1.6, alpha=0.95)
			for idx in tplot:
				ax2.annotate(
					f"{t_sec[idx]:.2f}",
					(float(P_x[idx]), float(P_y[idx])),
					textcoords="offset points",
					xytext=(2, 2),
					ha="left",
					va="bottom",
					fontsize=6,
					color="#111111",
					alpha=0.85,
				)
		if mu_nopress_c is not None:
			ax2.scatter(N_x[tplot], N_y[tplot], c=tplot, cmap="coolwarm", s=50, edgecolors="none")
			ax2.plot(N_x[tplot], N_y[tplot], color="magenta", linewidth=1.6, alpha=0.95)
			for idx in tplot:
				ax2.annotate(
					f"{t_sec[idx]:.2f}",
					(float(N_x[idx]), float(N_y[idx])),
					textcoords="offset points",
					xytext=(2, 2),
					ha="left",
					va="bottom",
					fontsize=6,
					color="#444444",
					alpha=0.75,
				)
		if use_decision_xy:
			ax2.axvline(dec_b, color="#777777", lw=1.0, linestyle="--")
	ax2.set_xlabel("decision axis" if dec_u is not None and (mu_press_c is not None or mu_nopress_c is not None) else "latent dim 1")
	ax2.set_ylabel("latent dim 1" if dec_u is not None and (mu_press_c is not None or mu_nopress_c is not None) else "latent dim 2")
	ax2.set_xticks([])
	ax2.set_yticks([])
	ax2.spines["top"].set_visible(False)
	ax2.spines["right"].set_visible(False)
	out2 = out_dir / f"{stem}_bgpfa_latents_2d.png"
	fig2.savefig(out2, dpi=200)
	print("saved:", out2)
	plt.close(fig2)

	# Interactive 3D widget: top-3 ARD-ranked latents.
	# This is shown (not saved) and is opened only after the 2D plot has been saved.
	if SHOW_3D_WIDGET:
		if X.shape[1] < 3:
			print("3D widget skipped: need at least 3 latent dimensions.")
			return
		# Condition mean trajectories in the shared latent space
		press_mask = press_mask.astype(bool)
		mu_trials_c = None
		if press_mask.shape[0] != lat_mu_all.shape[0]:
			print("3D widget: press/no-press labels missing or mismatched; showing trial 0 only.")
			mu_press = None
			mu_nopress = None
		else:
			mu_sorted = lat_mu_all[..., order]  # (ntrials, T, d_fit)
			shared_anchor_3 = None
			if CENTER_BASELINE_SHARED and base_idx.size > 0:
				shared_anchor_3 = mu_sorted[:, base_idx, :].mean(axis=(0, 1), keepdims=False)[None, :]  # (1, d_fit)
			if int(press_mask.sum()) >= 1:
				mu_press = mu_sorted[press_mask, :, :].mean(axis=0)  # (T, d_fit)
			else:
				mu_press = None
			if int((~press_mask).sum()) >= 1:
				mu_nopress = mu_sorted[~press_mask, :, :].mean(axis=0)
			else:
				mu_nopress = None
			# Also keep per-trial latents for plotting "obs points" in the same centered space.
			if CENTER_BASELINE_SHARED and shared_anchor_3 is not None:
				mu_trials_c = mu_sorted - shared_anchor_3[None, :, :]
			elif base_idx.size > 0:
				anchors = mu_sorted[:, base_idx, :].mean(axis=1, keepdims=True)  # (ntrials, 1, d_fit)
				mu_trials_c = mu_sorted - anchors
			else:
				mu_trials_c = mu_sorted
		if CENTER_BASELINE_SHARED:
			mu_press_c = center_with_anchor(mu_press, shared_anchor_3) if mu_press is not None else None
			mu_nopress_c = center_with_anchor(mu_nopress, shared_anchor_3) if mu_nopress is not None else None
		else:
			mu_press_c = center_with_anchor(mu_press, anchor_from_mu(mu_press)) if mu_press is not None else None
			mu_nopress_c = center_with_anchor(mu_nopress, anchor_from_mu(mu_nopress)) if mu_nopress is not None else None

		# 3D basis: decision axis + orthogonal completion (or fall back to top-3 latents)
		if dec_u is not None:
			# Prefer axes: [decision axis, latent dim 1, latent dim 2] (in the ARD-sorted basis)
			e1 = dec_u.astype(float)
			e1n = float(np.linalg.norm(e1))
			if e1n == 0:
				e1 = np.zeros((D_FIT,), dtype=float)
				e1[0] = 1.0
			else:
				e1 = e1 / e1n
			e2 = np.zeros((D_FIT,), dtype=float)
			e2[0] = 1.0
			e3 = np.zeros((D_FIT,), dtype=float)
			if D_FIT > 1:
				e3[1] = 1.0
			else:
				e3[0] = 1.0
			# Gram-Schmidt
			v2 = e2 - float(e2.dot(e1)) * e1
			v2n = float(np.linalg.norm(v2))
			if v2n < 1e-8:
				v2 = np.random.RandomState(0).normal(size=(D_FIT,)).astype(float)
				v2 = v2 - float(v2.dot(e1)) * e1
				v2n = float(np.linalg.norm(v2))
			v2 = v2 / (v2n if v2n > 0 else 1.0)
			v3 = e3 - float(e3.dot(e1)) * e1 - float(e3.dot(v2)) * v2
			v3n = float(np.linalg.norm(v3))
			if v3n < 1e-8:
				v3 = np.random.RandomState(1).normal(size=(D_FIT,)).astype(float)
				v3 = v3 - float(v3.dot(e1)) * e1 - float(v3.dot(v2)) * v2
				v3n = float(np.linalg.norm(v3))
			v3 = v3 / (v3n if v3n > 0 else 1.0)
			B = np.stack([e1, v2, v3], axis=1)  # (d_fit, 3)
		else:
			B = np.eye(D_FIT, dtype=float)[:, :3]

		fig3 = plt.figure(figsize=(7, 6), constrained_layout=True)
		ax3 = fig3.add_subplot(111, projection="3d")

		# Optional: scatter per-trial latent "obs points" behind the mean trajectories.
		# Color by condition: press=green, no-press=pink.
		if mu_trials_c is not None and press_mask.shape[0] == mu_trials_c.shape[0]:
			obs_alpha = 0.08
			obs_size = 6
			if int(press_mask.sum()) >= 1:
				Pobs = (mu_trials_c[press_mask][:, tplot, :].reshape(-1, D_FIT) @ B)
				ax3.scatter(
					Pobs[:, 0],
					Pobs[:, 1],
					Pobs[:, 2],
					color="green",
					alpha=obs_alpha,
					s=obs_size,
					depthshade=False,
					edgecolors="none",
				)
			if int((~press_mask).sum()) >= 1:
				Nobs = (mu_trials_c[~press_mask][:, tplot, :].reshape(-1, D_FIT) @ B)
				ax3.scatter(
					Nobs[:, 0],
					Nobs[:, 1],
					Nobs[:, 2],
					color="pink",
					alpha=obs_alpha,
					s=obs_size,
					depthshade=False,
					edgecolors="none",
				)

		# Plot condition means if available; otherwise fall back to trial 0
		if mu_press_c is None and mu_nopress_c is None:
			X3 = X @ B  # (T, 3)
			ax3.scatter(
				X3[tplot, 0],
				X3[tplot, 1],
				X3[tplot, 2],
				c=tplot,
				cmap="coolwarm",
				s=28,
				depthshade=False,
				edgecolors="none",
			)
			for idx in tplot:
				ax3.text(
					float(X3[idx, 0]),
					float(X3[idx, 1]),
					float(X3[idx, 2]),
					f"{t_sec[idx]:.2f}",
					fontsize=7,
					color="#111111",
					alpha=0.9,
				)
		else:
			P3 = (mu_press_c @ B) if mu_press_c is not None else None
			N3 = (mu_nopress_c @ B) if mu_nopress_c is not None else None
			if mu_press_c is not None:
				ax3.scatter(
					P3[tplot, 0],
					P3[tplot, 1],
					P3[tplot, 2],
					c=tplot,
					cmap="coolwarm",
					s=30,
					depthshade=False,
					edgecolors="none",
				)
				for idx in tplot:
					ax3.text(
						float(P3[idx, 0]),
						float(P3[idx, 1]),
						float(P3[idx, 2]),
						f"{t_sec[idx]:.2f}",
						fontsize=7,
						color="#111111",
						alpha=0.85,
					)
			if mu_nopress_c is not None:
				ax3.scatter(
					N3[tplot, 0],
					N3[tplot, 1],
					N3[tplot, 2],
					c=tplot,
					cmap="coolwarm",
					s=30,
					depthshade=False,
					edgecolors="none",
				)
				for idx in tplot:
					ax3.text(
						float(N3[idx, 0]),
						float(N3[idx, 1]),
						float(N3[idx, 2]),
						f"{t_sec[idx]:.2f}",
						fontsize=7,
						color="#444444",
						alpha=0.75,
					)

			# Overlay condition trajectories as lines (press=green, no-press=magenta)
			if mu_press_c is not None:
				ax3.plot(
					P3[tplot, 0],
					P3[tplot, 1],
					P3[tplot, 2],
					color="green",
					linewidth=1.6,
					alpha=0.95,
				)
			if mu_nopress_c is not None:
				ax3.plot(
					N3[tplot, 0],
					N3[tplot, 1],
					N3[tplot, 2],
					color="magenta",
					linewidth=1.6,
					alpha=0.95,
				)
		ax3.set_xlabel("decision axis" if dec_u is not None else "latent dim 1")
		ax3.set_ylabel("latent dim 1 (orth)" if dec_u is not None else "latent dim 2")
		ax3.set_zlabel("latent dim 2" if dec_u is not None else "latent dim 3")
		ax3.set_title("bGPFA latent trajectories (press vs no-press; decision axis view)")
		# Keep it clean like the 2D plot
		ax3.set_xticks([])
		ax3.set_yticks([])
		ax3.set_zticks([])
		plt.show()
		plt.close(fig3)


def main():
	args = [Path(p) for p in sys.argv[1:]]
	if len(args) != 1:
		print("usage: python bgpfaAlignment.py <csv_file>")
		return
	save_raw_activity_heatmap(args[0], RAT_ID)


if __name__ == "__main__":
	main()

