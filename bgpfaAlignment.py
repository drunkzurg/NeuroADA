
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
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# mgplvm-pytorch (Bayesian GPFA)
import torch
import mgplvm as mgp
import time


# -------------------- User parameters --------------------

RAT_ID = 6

# Extinction trials (inclusive)
TRIAL_MIN = 50
TRIAL_MAX = 100

# DS+ only (trial_type==1)
DS_PLUS_ONLY = True

# Data bins: 100 bins spanning -1..4 seconds (50 ms per bin)
BIN_MS = 50

# How to collapse trial-to-trial spread into a per-cell sigma for Gaussian likelihood.
# - "mean": mean over time of std(trials)
# - "rms":  sqrt(mean over time of var(trials))
SIGMA_AGG = "rms"

# bGPFA fit parameters (mgplvm)
DO_FIT_BGPFA = True
D_FIT = 10
ELL0_BINS = 200 / BIN_MS  # ~200 ms in bins
RHO = 2.0
MAX_STEPS = 600
N_MC = 5
LRATE = 7.5e-2
PRINT_EVERY = 100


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
	# -1..4 seconds inclusive of bins (100 bins, 50 ms)
	return np.arange(100) * (BIN_MS / 1000.0) - 1.0


def epoch_markers_seconds() -> list[float]:
	# Established epochs in this project:
	# Baseline: -1..0
	# ToneR: 0..0.4
	# ToneS: 0.5..3.0
	# Lever: 3.0..3.4
	# Analysis domain often shown to 3.5
	return [0.0, 0.4, 0.5, 3.0, 3.4, 3.5]


def compute_rat_extinction_mean(df: pd.DataFrame, rat_id: int) -> np.ndarray:
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	use = df[(df["rat_id"] == rat_id) & (df["trial_num"] >= TRIAL_MIN) & (df["trial_num"] <= TRIAL_MAX)].copy()
	if DS_PLUS_ONLY:
		use = use[use["trial_type"] == 1]
	if use.empty:
		return np.zeros((0, 100), dtype=float)
	# Average per cell across the selected trials, keeping raw values.
	mat = use.groupby(["rat_id", "cell_id"])[bin_cols].mean()
	return mat.to_numpy(dtype=float)


def build_dsplus_trial_tensor(
	df: pd.DataFrame,
	rat_id: int,
	trial_min: int,
	trial_max: int,
) -> tuple[np.ndarray, list[int], list[int]]:
	"""Return Y with shape (n_trials, n_cells, 100) for DS+ extinction trials.

	We prefer a complete rectangular tensor with no NaNs for mgplvm.
	Strategy:
	- Try to keep only cells that have all desired trials (trial_min..trial_max).
	- If that yields no cells, fall back to the intersection of trials available across cells.
	"""
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	use = df[(df["rat_id"] == rat_id) & (df["trial_num"] >= trial_min) & (df["trial_num"] <= trial_max)].copy()
	use = use[use["trial_type"] == 1] if DS_PLUS_ONLY else use
	if use.empty:
		return np.zeros((0, 0, 100), dtype=float), [], []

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
		return Y_cells_trials, trial_nums, cell_ids

	# Fallback: intersection of trials across all available cells
	all_cells = sorted([int(x) for x in grp.index.get_level_values(0).unique()])
	per_cell_trials = grp.reset_index().groupby("cell_id")["trial_num"].apply(lambda s: set(int(x) for x in s.values))
	common_trials = set(desired_trials)
	for s in per_cell_trials.values:
		common_trials &= s
	trial_nums = sorted(common_trials)
	if not trial_nums or not all_cells:
		return np.zeros((0, 0, 100), dtype=float), [], []

	cell_ids = all_cells
	mat = grp.unstack("trial_num").reindex(cell_ids)
	Y_cells_trials = np.stack([
		mat.xs(tn, axis=1, level=1).to_numpy(dtype=float) for tn in trial_nums
	], axis=0)
	return Y_cells_trials, trial_nums, cell_ids


def estimate_sigma_from_trials(Y_trials: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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

	sigma_t = np.std(Y_trials, axis=0, ddof=0)  # (n_cells, 100)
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

	# Build trial tensor and estimate sigma for later Gaussian likelihood modeling
	Y_trials, trial_nums, cell_ids = build_dsplus_trial_tensor(df, rat_id, TRIAL_MIN, TRIAL_MAX)
	if Y_trials.shape[0] >= 2 and Y_trials.shape[1] >= 1:
		sigma_cells, sigma_t = estimate_sigma_from_trials(Y_trials)
		print(f"DS+ extinction tensor: trials {len(trial_nums)}, cells {len(cell_ids)}, shape {tuple(Y_trials.shape)}")
		print(
			"sigma (trial-to-trial) per cell:",
			f"mean {float(np.mean(sigma_cells)):.3f}",
			f"sd {float(np.std(sigma_cells, ddof=0)):.3f}",
			f"min {float(np.min(sigma_cells)):.3f}",
			f"max {float(np.max(sigma_cells)):.3f}",
			f"(agg={SIGMA_AGG})",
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

		if DO_FIT_BGPFA:
			fit_bgpfa_and_plots(
				Y_trials=Y_trials,
				sigma_cells=sigma_cells,
				out_dir=out_dir,
				stem=f"{csv_path.stem}_rat{rat_id}",
			)
	else:
		print("DS+ extinction tensor: insufficient data to estimate sigma (need >=2 trials and >=1 cell).")


def fit_bgpfa_and_plots(
	Y_trials: np.ndarray,
	sigma_cells: np.ndarray,
	out_dir: Path,
	stem: str,
):
	"""Fit mgplvm bGPFA (Gaussian likelihood) and save MIT-style diagnostic plots."""
	device = mgp.utils.get_device()
	ntrials, n, T = Y_trials.shape
	print(f"fitting bGPFA: device {device}, trials {ntrials}, cells {n}, T {T}, d_fit {D_FIT}")

	data = torch.tensor(Y_trials, dtype=torch.get_default_dtype()).to(device)
	ts = np.arange(T)
	fit_ts = torch.tensor(ts, dtype=torch.get_default_dtype())[None, None, :].to(device)

	# Likelihood: Gaussian because bins are z-scores.
	sig = np.maximum(sigma_cells.astype(float), 1e-3)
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

	train_ps = mgp.crossval.training_params(
		max_steps=MAX_STEPS,
		n_mc=N_MC,
		lrate=LRATE,
		callback=cb,
		print_every=np.nan,
	)
	_ = mgp.crossval.train_model(mod, data, train_ps)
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

	# MIT-style: 2D latent trajectory for two most informative dimensions
	X = mod.lat_dist.lat_mu.detach().cpu().numpy()[0, ...]  # (T, d_fit)
	order = np.argsort(-dim_scales)
	X = X[..., order]

	if ell_bins is not None:
		taus_ms = ell_bins[order] * BIN_MS
		print("learned timescales (ms):", np.round(taus_ms).astype(int))

	# Use the established experiment window (-1..3.5s)
	t_sec = -1.0 + np.arange(T) * (BIN_MS / 1000.0)
	tplot = np.where(t_sec <= 3.5)[0]
	fig2, ax2 = plt.subplots(figsize=(6, 5), constrained_layout=True)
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
	ax2.set_xlabel("latent dim 1")
	ax2.set_ylabel("latent dim 2")
	ax2.set_xticks([])
	ax2.set_yticks([])
	ax2.spines["top"].set_visible(False)
	ax2.spines["right"].set_visible(False)
	out2 = out_dir / f"{stem}_bgpfa_latents_2d.png"
	fig2.savefig(out2, dpi=200)
	print("saved:", out2)


def main():
	args = [Path(p) for p in sys.argv[1:]]
	if len(args) != 1:
		print("usage: python bgpfaAlignment.py <csv_file>")
		return
	save_raw_activity_heatmap(args[0], RAT_ID)


if __name__ == "__main__":
	main()

