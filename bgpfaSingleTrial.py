"""bgpfaSingleTrial.py

Fit bGPFA (mgplvm-pytorch) for one rat and plot a SINGLE trial latent trajectory.

Design:
- This script fits on *one* trial only: (RAT_ID, TRIAL_NUM).
- Cells are included only if they contain that trial (no trial intersection logic).
- Gaussian likelihood uses a fixed per-cell sigma (since there is no trial-to-trial
  variability to estimate when n_trials=1).

Run:
	python bgpfaSingleTrial.py path\to\file.csv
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


#+#+#+#+-------------------- User parameters --------------------

# Single-trial selection
RAT_ID = 11
TRIAL_NUM = 85  # which trial_num to plot (must exist in the training tensor)

# Data bins: 100 bins spanning -1..4 seconds (50 ms per bin)
BIN_MS = 50  # ms per time bin

# Absolute time of bin_1 in seconds relative to cue onset.
# (This project uses -1..4s with 100 bins by default.)
TIME_START_SEC = -1.0

# Optional: restrict the GPFA fit/plots to a time window (seconds from cue onset).
# Examples:
# - Fit only baseline+early cue: FIT_TMIN_SEC=-1.0; FIT_TMAX_SEC=0.5
# - Fit only cue period:        FIT_TMIN_SEC=0.0;  FIT_TMAX_SEC=3.0
# Set either one to None to disable windowing.
# FIT_TMIN_SEC: float | None = None
FIT_TMIN_SEC = -1.0
FIT_TMAX_SEC = 3.5

# How to collapse trial-to-trial spread into a per-cell sigma for Gaussian likelihood.
# With single-trial fitting, sigma cannot be estimated from trial-to-trial spread.
# Since bins are z-scored in this project, a reasonable default is sigma≈1.
SIGMA_FIXED = 1.0

# Smoothness/overfitting knob: scale the fixed Gaussian sigma passed to the model.
# Larger values encourage smoother latents (less bending) but can underfit.
SIGMA_SCALE = 2.0  # global multiplier on fixed sigma (bigger => smoother latents)

# bGPFA fit parameters (mgplvm)
D_FIT = 4  # number of latent dimensions to fit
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

# Plots
# Keep this script minimal and consistent:
# - Always plots the full fit window.
# - Saves only the core figures needed to verify correctness.

# Single-trial stability helpers
# IMPORTANT: With a Gaussian observation model and NO bias term, centering the *data* helps a lot.
# The multi-trial/averaged pipeline effectively benefits from averaging (noise cancels) and
# better mean estimation; a single trial often looks "untrained" if the model has to explain
# a big per-cell offset.
CENTER_DATA_BASELINE = True  # subtract per-cell baseline mean (-1..0s) from Y before fitting

# MIT-style sanity check: compare against FA (or PCA fallback) on the same window.
PLOT_FA_COMPARISON = True

# Plot span behavior:
# All plots use the full fit window produced by FIT_TMIN_SEC/FIT_TMAX_SEC.
# (Remove any separate plot window to avoid confusing inconsistencies.)

# Reproducibility / debugging
SEED = 0

# Force-smoothing switch: if you suspect "no GP smoothing", freeze ell.
# This makes the posterior prefer slow trajectories even if the data is noisy.
FREEZE_ELL = False
ELL_FIXED_MS = 500.0  # only used if FREEZE_ELL=True

# Prevent degenerate "no-smoothing" solutions where ell collapses below the sampling bin.
# If learned ell << BIN_MS, the GP prior permits near-white trajectories and latents look FA-like.
CLAMP_ELL_MIN = True
ELL_MIN_MS = 200.0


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


def time_axis_for_T(T: int, time_start_sec: float) -> np.ndarray:
	return np.arange(int(T)) * (BIN_MS / 1000.0) + float(time_start_sec)


def build_trial_tensor_single_trial(
	df: pd.DataFrame,
	rat_id: int,
	trial_num: int,
) -> tuple[np.ndarray, list[int]]:
	"""Build Y with shape (1, n_cells, 100) for one (rat_id, trial_num).

	Cells are included only if they have that trial_num.

	Returns
	-------
	Y_trials : (1, n_cells, 100)
	cell_ids : list[int]
	"""
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	use = df[(df["rat_id"] == rat_id) & (df["trial_num"] == int(trial_num))].copy()
	if use.empty:
		return np.zeros((0, 0, 100), dtype=float), []

	# rows should be unique per cell_id; if not, average duplicates
	grp = use.groupby(["cell_id"], sort=True)[bin_cols].mean()
	cell_ids = sorted([int(x) for x in grp.index.values])
	if not cell_ids:
		return np.zeros((0, 0, 100), dtype=float), []

	Y_cells_T = grp.reindex(cell_ids).to_numpy(dtype=float)  # (n_cells, 100)
	Y_trials = Y_cells_T[None, :, :]  # (1, n_cells, 100)
	return Y_trials, cell_ids


def slice_fit_window(Y_trials: np.ndarray, time_start_sec: float) -> tuple[np.ndarray, float, np.ndarray]:
	"""Slice (trials,cells,T) tensor to FIT_TMIN_SEC..FIT_TMAX_SEC; return idx used."""
	Tfull = int(Y_trials.shape[-1])
	t_full = float(time_start_sec) + np.arange(Tfull) * (BIN_MS / 1000.0)
	if FIT_TMIN_SEC is None and FIT_TMAX_SEC is None:
		idx = np.arange(Tfull, dtype=int)
		return Y_trials, float(time_start_sec), idx
	tmin = float(FIT_TMIN_SEC) if FIT_TMIN_SEC is not None else float(t_full[0])
	tmax = float(FIT_TMAX_SEC) if FIT_TMAX_SEC is not None else float(t_full[-1])
	idx = np.where((t_full >= tmin) & (t_full <= tmax))[0]
	if idx.size < 2:
		return Y_trials, float(time_start_sec), np.arange(Tfull, dtype=int)
	Y_fit = Y_trials[:, :, idx]
	return Y_fit, float(t_full[int(idx[0])]), idx


def center_single_trial_data(Y_trials: np.ndarray, t_sec: np.ndarray) -> np.ndarray:
	"""Center (ntrial,n,T) in a way that is consistent across training + plotting."""
	Y = np.array(Y_trials, dtype=float, copy=True)
	if Y.size == 0:
		return Y
	if not CENTER_DATA_BASELINE:
		return Y
	base_idx = np.where((t_sec >= -1.0) & (t_sec < 0.0))[0]
	if base_idx.size > 0:
		baseline = Y[:, :, base_idx].mean(axis=-1, keepdims=True)
		return Y - baseline
	# fallback: remove per-cell mean across time
	return Y - Y.mean(axis=-1, keepdims=True)


def fit_and_plot_single_trial(
	Y_trials: np.ndarray,
	sigma_fixed: float,
	out_dir: Path,
	stem: str,
	trial_num_to_plot: int,
	time_start_sec: float,
):
	device = mgp.utils.get_device()
	# Reproducible training (helps when comparing runs / hyperparameters)
	np.random.seed(int(SEED))
	torch.manual_seed(int(SEED))

	ntrials, n, T = Y_trials.shape
	if ntrials != 1:
		print(f"warning: expected 1 trial, got {ntrials}")
	if n < 1 or T < 2:
		print("insufficient data to fit")
		return

	t_sec = time_axis_for_T(T, time_start_sec)
	plot_idx = np.arange(T, dtype=int)
	print(f"time span (sec): {t_sec[0]:.3f} .. {t_sec[-1]:.3f} (T={int(T)} bins)")
	if not np.isfinite(t_sec).all():
		raise ValueError("non-finite time axis")
	if not np.isclose(float(t_sec[0]), float(time_start_sec), atol=1e-9):
		print("warning: t_sec[0] != time_start_sec; check TIME_START_SEC / fit slicing")

	# Center data ONCE and use it consistently (initialization, training, recon plots)
	Y_fit_np = center_single_trial_data(Y_trials, t_sec)
	data = torch.tensor(Y_fit_np, dtype=torch.get_default_dtype(), device=device)
	ts = torch.tensor(np.arange(T), dtype=torch.get_default_dtype(), device=device)[None, None, :]

	# Likelihood: Gaussian because bins are z-scores.
	sig = float(max(float(sigma_fixed) * float(SIGMA_SCALE), 1e-3))
	sig_vec = np.full((n,), sig, dtype=float)
	lik = mgp.likelihoods.Gaussian(
		n,
		sigma=torch.tensor(sig_vec, dtype=torch.get_default_dtype(), device=device),
		learn_sigma=False,
	)

	manif = mgp.manifolds.Euclid(T, D_FIT)
	var_dist = mgp.rdist.GP_circ(manif, T, ntrials, ts, _scale=1, ell=ELL0_BINS)
	lprior = mgp.lpriors.Null(manif)

	mod = mgp.models.Lvgplvm(
		n,
		T,
		D_FIT,
		ntrials,
		var_dist,
		lprior,
		lik,
		Y=Y_fit_np,
		learn_scale=False,
		ard=True,
		rel_scale=RHO,
	).to(device)

	# Configure ell constraints BEFORE training
	if FREEZE_ELL:
		try:
			ell_bins_fixed = float(ELL_FIXED_MS) / float(BIN_MS)
			if hasattr(mod.lat_dist, "_ell") and isinstance(mod.lat_dist._ell, torch.nn.Parameter):
				with torch.no_grad():
					ell_bins_t = torch.tensor(ell_bins_fixed, dtype=mod.lat_dist._ell.dtype, device=mod.lat_dist._ell.device)
					ell_param = mgp.utils.inv_softplus(ell_bins_t)
					mod.lat_dist._ell.data[:] = torch.full_like(mod.lat_dist._ell.data, ell_param)
				mod.lat_dist._ell.requires_grad_(False)
				print(f"FREEZE_ELL on: ell fixed to ~{ELL_FIXED_MS:.0f} ms")
			else:
				print("FREEZE_ELL requested but could not access latent dist _ell parameter")
		except Exception:
			print("FREEZE_ELL requested but failed; continuing with learnable ell")

	_ell_min_param = None
	if (not FREEZE_ELL) and CLAMP_ELL_MIN:
		try:
			ell_bins_min = float(max(float(ELL_MIN_MS) / float(BIN_MS), 1e-6))
			_ell_min_param = mgp.utils.inv_softplus(
				torch.tensor(ell_bins_min, dtype=mod.lat_dist._ell.dtype, device=mod.lat_dist._ell.device)
			).item()
			print(f"CLAMP_ELL_MIN on: ell >= ~{ELL_MIN_MS:.0f} ms")
		except Exception:
			_ell_min_param = None

	print(f"fitting bGPFA: device {device}, trials {ntrials}, cells {n}, T {T}, d_fit {D_FIT}")

	# ----------------- Training (MIT-style callback) -----------------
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
		# enforce ell lower bound
		if _ell_min_param is not None:
			try:
				with torch.no_grad():
					mod_cb.lat_dist._ell.data.clamp_(min=float(_ell_min_param))
			except Exception:
				pass

		if i % int(PRINT_EVERY) == 0:
			sd_log = np.log(mod_cb.obs.dim_scale.detach().cpu().numpy().flatten())
			print(
				"iter:",
				i,
				"time:",
				f"{round(time.time() - t0)}s",
				"log scales:",
				np.round(sd_log[np.argsort(-sd_log)], 2),
			)

		# early stop metrics sampled on a cadence
		if not EARLY_STOP:
			return False
		if i < int(ES_MIN_STEPS):
			return False
		if i % int(ES_CHECK_EVERY) != 0:
			return False

		try:
			with torch.no_grad():
				lik_s, kl_s = mod_cb.forward(data, n_mc=int(ES_EVAL_N_MC))
				den = float(ntrials * n * T)
				elbo_pt = float((lik_s - kl_s).detach().cpu().item()) / den
				recon_nll_pt = float((-lik_s).detach().cpu().item()) / den
				sd_log = np.log(mod_cb.obs.dim_scale.detach().cpu().numpy().flatten())
				top_sd = float(np.max(sd_log))
			_hist_elbo.append(elbo_pt)
			_hist_top_sd.append(top_sd)
			_hist_recon.append(recon_nll_pt)
		except Exception:
			return False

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
			return True
		return False

	train_ps = mgp.crossval.training_params(
		max_steps=MAX_STEPS,
		n_mc=N_MC,
		lrate=LRATE,
		callback=cb,
		print_every=np.nan,
	)

	_ = mgp.crossval.train_model(mod, data, train_ps)
	print(f"done fitting in {time.time() - t0:.1f}s")

	# ----------------- Post-fit diagnostics -----------------
	dim_scales_log = np.log(mod.obs.dim_scale.detach().cpu().numpy().flatten())
	order = np.argsort(-dim_scales_log)

	try:
		ell_bins = mod.lat_dist.ell.detach().cpu().numpy().flatten()
		taus_ms = ell_bins[order] * float(BIN_MS)
		print("learned timescales (ms):", np.round(taus_ms).astype(int))
	except Exception:
		pass

	# ARD diagnostic
	try:
		nus = np.sqrt(np.mean(mod.lat_dist.nu.detach().cpu().numpy() ** 2, axis=(0, -1)))
	except Exception:
		lat_mu_tmp = mod.lat_dist.lat_mu.detach().cpu().numpy()
		nus = np.sqrt(np.mean(lat_mu_tmp ** 2, axis=(0, 1)))
	fig1, ax1 = plt.subplots(figsize=(6, 5), constrained_layout=True)
	ax1.scatter(dim_scales_log, nus, c="#111111", marker="x", s=80)
	ax1.set_xlabel(r"$\log\, s_d$")
	ax1.set_ylabel("latent mean scale")
	ax1.spines["top"].set_visible(False)
	ax1.spines["right"].set_visible(False)
	out1 = out_dir / f"{stem}_trial{trial_num_to_plot}_dim_scales.png"
	fig1.savefig(out1, dpi=200)
	print("saved:", out1)
	plt.close(fig1)

	# Extract posterior latent mean (this is what MIT uses)
	lat_mu = mod.lat_dist.lat_mu.detach().cpu().numpy()  # (ntrials, T, d_fit)
	X = lat_mu[0, :, :][:, order]

	# bGPFA vs FA/PCA comparison over the SAME bins as the main 2D figure
	if PLOT_FA_COMPARISON and X.shape[1] >= 2:
		Ymat = Y_fit_np[0, :, :].T  # (T, n)
		method = "FA"
		try:
			from sklearn.decomposition import FactorAnalysis

			fa = FactorAnalysis(2)
			Xfa = fa.fit_transform(Ymat)
		except Exception as e:
			method = "PCA"
			print(f"FA unavailable/failed ({type(e).__name__}: {e}); falling back to PCA")
			Yc = Ymat - Ymat.mean(axis=0, keepdims=True)
			U, S, _Vt = np.linalg.svd(Yc, full_matrices=False)
			Xfa = U[:, :2] * S[:2][None, :]

		figc, axc = plt.subplots(1, 2, figsize=(10, 4.8), constrained_layout=True)
		axc[0].scatter(X[plot_idx, 0], X[plot_idx, 1], c=plot_idx, cmap="coolwarm", s=55, edgecolors="none")
		axc[0].set_title("Bayesian GPFA")
		axc[1].scatter(Xfa[plot_idx, 0], Xfa[plot_idx, 1], c=plot_idx, cmap="coolwarm", s=55, edgecolors="none")
		axc[1].set_title(method)
		for a in axc:
			a.set_xlabel("dim 1")
			a.set_ylabel("dim 2")
			a.set_xticks([])
			a.set_yticks([])
			a.spines["top"].set_visible(False)
			a.spines["right"].set_visible(False)
		outc = out_dir / f"{stem}_trial{trial_num_to_plot}_bgpfa_vs_{method.lower()}.png"
		figc.savefig(outc, dpi=200)
		print("saved:", outc)
		plt.close(figc)

	# Main 2D plot (uses plot_idx, same as comparison)
	fig2, ax2 = plt.subplots(figsize=(6, 5), constrained_layout=True)
	ax2.scatter(X[plot_idx, 0], X[plot_idx, 1], c=plot_idx, cmap="coolwarm", s=55, edgecolors="none")
	ax2.plot(X[plot_idx, 0], X[plot_idx, 1], color="#111111", lw=1.4, alpha=0.9)
	for idx in plot_idx:
		ax2.annotate(
			f"{t_sec[idx]:.2f}",
			(float(X[idx, 0]), float(X[idx, 1])),
			textcoords="offset points",
			xytext=(2, 2),
			ha="left",
			va="bottom",
			fontsize=6,
			color="#111111",
			alpha=0.85,
		)
	ax2.set_title(f"bGPFA single-trial posterior latent mean (rat {RAT_ID}, trial {trial_num_to_plot})")
	ax2.set_xlabel("latent dim 1")
	ax2.set_ylabel("latent dim 2")
	ax2.set_xticks([])
	ax2.set_yticks([])
	ax2.spines["top"].set_visible(False)
	ax2.spines["right"].set_visible(False)
	out2 = out_dir / f"{stem}_trial{trial_num_to_plot}_latents_2d.png"
	fig2.savefig(out2, dpi=200)
	print("saved:", out2)
	plt.close(fig2)

	# (3D widget + other diagnostics intentionally removed to keep this script minimal.)


def run_single_trial(csv_path: Path, rat_id: int, trial_num: int):
	df = assign_cell_ids(load_df(csv_path))
	Y_trials, cell_ids = build_trial_tensor_single_trial(df, rat_id, trial_num)
	if Y_trials.shape[0] < 1 or Y_trials.shape[1] < 1:
		print("insufficient data to fit: need >=1 cell for the requested (rat, trial)")
		return
	print(f"tensor: trials {int(Y_trials.shape[0])}, cells {len(cell_ids)}, shape {tuple(Y_trials.shape)}")

	# Fit window slice
	Y_fit, fit_time_start_sec, idx = slice_fit_window(Y_trials, float(TIME_START_SEC))
	if idx.size != Y_trials.shape[-1]:
		print(f"fit window: bins {int(idx[0])}..{int(idx[-1])} (T={int(len(idx))})")

	# Fixed sigma (single-trial fit)
	sigma_fixed = float(SIGMA_FIXED)
	out_dir = csv_path.parent / "bgpfa_single_trial"
	out_dir.mkdir(parents=True, exist_ok=True)
	stem = f"{csv_path.stem}_rat{rat_id}" 
	fit_and_plot_single_trial(
		Y_trials=Y_fit,
		sigma_fixed=sigma_fixed,
		out_dir=out_dir,
		stem=stem,
		trial_num_to_plot=trial_num,
		time_start_sec=fit_time_start_sec,
	)


def main():
	args = [Path(p) for p in sys.argv[1:]]
	if len(args) != 1:
		print("usage: python bgpfaSingleTrial.py <csv_file>")
		return
	run_single_trial(args[0], RAT_ID, TRIAL_NUM)


if __name__ == "__main__":
	main()

