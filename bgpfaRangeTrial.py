"""bgpfaRangeTrial.py

Pragmatic scaffold for *trial-range* averaging semantics used before bGPFA.

This file intentionally contains ONLY the parts needed to reliably construct:
- A rectangular trial tensor Y with shape (n_trials, n_cells, T)
- The per-cell *trial-averaged* activity (mean across trials)
- The per-cell/time *trial-to-trial variation* sigma(t) used later as
	measurement noise in bGPFA

Key semantic constraint for this project:
- "Cells" are defined by *trial_num resets* (a new cell block begins when
	trial_num wraps back to 1). We do NOT use unit_id for cell identity.

CSV schema (headerless rows):
  [rat_id, unit_id, trial_num, trial_type, behavior, bin_1, ..., bin_N]

Where:
- trial_type: 1=DS+, 0=DS-
- behavior: project-specific (commonly press=1, no-press=0)
- bins are typically z-scored values

Run:
	python bgpfaRangeTrial.py path\\to\\file.csv

Outputs:
- Prints a concise summary + the built tensor shapes/time span.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -------------------- User parameters --------------------

CSV_N_BINS = 100  # expected number of bin columns in the CSV
BIN_MS = 50
TIME_START_SEC = -1.0  # time of bin_1 relative to cue onset

# Build mode
MODE: Literal["single_trial", "trial_range"] = "trial_range"

# Selection
RAT_ID = 7
TRIAL_NUM = 85  # used if MODE == "single_trial"
TRIAL_MIN = 50  # used if MODE == "trial_range"
TRIAL_MAX = 150

# Optional: filter by DS trial type in trial range
DS_TRIAL_TYPE: Literal["plus", "minus", "both"] = "plus"

# Optional: slice to a time window (applied AFTER tensor building)
TMIN_SEC: float | None = -1.0
TMAX_SEC: float | None = 3.5

# Sigma aggregation across time (for later bGPFA Gaussian likelihood)
SIGMA_AGG: Literal["rms", "mean"] = "rms"

# If True, estimate sigma from within-behavior variability (press vs no-press)
# and pool the variances into a single σ(t) PER CELL (and per time-bin).
#
# Important: this does NOT create a global sigma shared by all cells.
# It estimates per-cell noise while avoiding inflating sigma due to
# press/no-press mean shifts (i.e., treating behavior as “noise”).
# per cell: weight by number of trials in each behavior 
SIGMA_WITHIN_BEHAVIOR = True


# Scale factor applied to the per-cell sigma that would be passed to a Gaussian likelihood.
# (Does not change the mean activity; just rescales the measurement-noise level.)
SIGMA_SCALE = 1.0

# Plotting
SAVE_PAIRED_HEATMAPS = True  # saves a 2-panel PNG: mean activity + sigma(t)
HEATMAP_CMAP = "Greys"

# Optional: quick Factor Analysis baseline on the windowed tensor.
# Fits FA on all (trial,time) observations with neurons/cells as features,
# then shows a 3D point cloud of the best 3 FA dimensions (by score variance).
DO_FIT_FA = False
FA_N_COMPONENTS = 4  # fit up to this many FA dimensions (>=3)
SHOW_FA_WIDGET = True
FA_POINT_ALPHA = 0.5
FA_POINT_SIZE = 6

# Optional: fit bGPFA (mgplvm-pytorch) on the filtered/windowed tensor.
# Uses a Gaussian likelihood with fixed per-cell sigma.
DO_FIT_BGPFA = True

# Optional: export fitted latents + metadata for downstream decoders.
# This writes a single compressed NPZ containing:
# - lat_mu: (n_trials, T, d_fit) posterior mean latents
# - order: ARD ranking (descending dim_scale)
# - t_sec: time axis for the windowed tensor
# - trial_nums, press_mask
# - plus some useful model scalars if available
EXPORT_BGPFA_LATENTS = True

# Optional: export diagnostic plots from Jensen & Kao tutorial.
# 1) ARD scatter: log(s_d) vs latent mean scale.
# 2) 2D mean trajectories: latent1 vs latent2 for press/no-press means.
SAVE_BGPFA_ARD_NU_PLOT = True
SAVE_BGPFA_MEAN_TRAJ_2D = True
BGPFA_EXPORT_DPI = 220

# For latent export
LATENTS_EXPORT_COMPRESS = True

# bGPFA parameters
D_FIT = 5  # upper bound on latent dimensionality (ARD will discard dims)
ELL0_BINS = 200 / BIN_MS  # initial GP lengthscale (~200 ms), expressed in bins
RHO = 2.0  # mgplvm rel_scale (initial latent prior scale/ GP amplitude/ latent variance (?))
MAX_STEPS = 4000
N_MC = 20
LRATE = 3.0e-2
PRINT_EVERY = 100

# 3D visualization
SHOW_BGPFA_WIDGET = True
BGPFA_POINT_ALPHA = 0.18
BGPFA_POINT_SIZE = 5
BGPFA_PRESS_COLOR = "#2b6cb0"  # blue
BGPFA_NOPRESS_COLOR = "#d53f8c"  # pink


# -------------------- Config + schema --------------------


@dataclass(frozen=True)
class CsvSchema:
	"""Headerless CSV schema for this project."""

	n_bins: int = CSV_N_BINS

	@property
	def meta_cols(self) -> list[str]:
		return ["rat_id", "unit_id", "trial_num", "trial_type", "behavior"]

	@property
	def bin_cols(self) -> list[str]:
		return [f"bin_{i+1}" for i in range(int(self.n_bins))]

	@property
	def all_cols(self) -> list[str]:
		return self.meta_cols + self.bin_cols

	@property
	def expected_ncols(self) -> int:
		return len(self.all_cols)


@dataclass(frozen=True)
class TimeParams:
	bin_ms: float = BIN_MS
	time_start_sec: float = TIME_START_SEC

	def time_axis(self, T: int) -> np.ndarray:
		return np.arange(int(T), dtype=float) * (float(self.bin_ms) / 1000.0) + float(self.time_start_sec)


# -------------------- Reading + validation --------------------


def read_neuro_csv(csv_path: Path, schema: CsvSchema) -> pd.DataFrame:
	"""Read the headerless neural CSV with strict column semantics."""
	csv_path = Path(csv_path)
	usecols = list(range(int(schema.expected_ncols)))
	df = pd.read_csv(
		csv_path,
		header=None,
		names=schema.all_cols,
		usecols=usecols,
		low_memory=False,
	)
	_validate_df(df, schema, csv_path)
	return df


def _validate_df(df: pd.DataFrame, schema: CsvSchema, csv_path: Path) -> None:
	missing = [c for c in schema.all_cols if c not in df.columns]
	if missing:
		raise ValueError(f"{csv_path}: missing columns: {missing}")

	# Basic dtype coercions (fail loudly if impossible)
	for c in ["rat_id", "unit_id", "trial_num", "trial_type", "behavior"]:
		df[c] = pd.to_numeric(df[c], errors="raise").astype(int)

	for c in schema.bin_cols:
		df[c] = pd.to_numeric(df[c], errors="raise").astype(float)

	if df.isna().any().any():
		# If NaNs exist after numeric coercion, something is off.
		bad = df.columns[df.isna().any(axis=0)].tolist()
		raise ValueError(f"{csv_path}: NaNs detected in columns: {bad}")


# -------------------- Semantics helpers --------------------


def filter_by_trial_type(df: pd.DataFrame, mode: str) -> pd.DataFrame:
	mode = str(mode).strip().lower()
	if mode in {"plus", "ds+", "+", "1"}:
		return df[df["trial_type"] == 1]
	if mode in {"minus", "ds-", "-", "0"}:
		return df[df["trial_type"] == 0]
	if mode in {"both", "all", "either"}:
		return df
	raise ValueError(f"Unknown DS_TRIAL_TYPE={mode!r}; expected plus/minus/both")


def assign_cell_ids(df: pd.DataFrame) -> pd.DataFrame:
	"""Assign a within-rat `cell_id` using *trial_num reset* semantics.

	We intentionally ignore `unit_id`.

	Rule:
	- Within each rat, rows are assumed to be ordered by acquisition/file order.
	- A new cell block starts whenever trial_num *resets* (i.e., decreases compared
	  to the previous row). This captures the common pattern:
	    1..150 (cell 1), 1..150 (cell 2), ...
	- This is more robust than checking `trial_num == 1` alone.
	"""
	df = df.sort_index().copy()
	df["cell_id"] = 0
	for rat_id, grp in df.groupby("rat_id"):
		idx = grp.index
		tn = grp["trial_num"].to_numpy(dtype=int)
		starts = np.zeros(int(tn.size), dtype=int)
		if tn.size > 0:
			starts[0] = 1
			# New cell when trial number resets/wraps
			starts[1:] = (tn[1:] <= tn[:-1]).astype(int)
		cell_ids = np.cumsum(starts)
		df.loc[idx, "cell_id"] = cell_ids.astype(int)
	return df


def estimate_sigma_from_trials(
	Y_trials: np.ndarray,
	*,
	press_mask: np.ndarray | None = None,
	sigma_within_behavior: bool | None = None,
) -> tuple[np.ndarray, np.ndarray, str]:
	"""Estimate trial-to-trial variability.

	Parameters
	----------
	Y_trials : array, shape (n_trials, n_cells, T)

	Returns
	-------
	sigma_cells : (n_cells,) aggregated sigma per cell across time
	sigma_t : (n_cells, T) per-time std across trials
	sigma_mode : str describing which estimator was used
	"""
	if Y_trials.ndim != 3 or int(Y_trials.shape[0]) < 2:
		raise ValueError("need Y_trials with >=2 trials to estimate sigma")
	# Default: std across all trials for each cell/time-bin
	sigma_t_all = np.std(Y_trials, axis=0, ddof=0)  # (n_cells, T)
	sigma_t = sigma_t_all
	sigma_mode = "all_trials"

	use_within = bool(SIGMA_WITHIN_BEHAVIOR) if sigma_within_behavior is None else bool(sigma_within_behavior)

	# When pooling within behavior, we ALWAYS weight by the number of trials
	# in each behavior (press vs no-press): vpool = (n1*v1 + n0*v0) / (n1+n0).
	# This is the standard pooled-variance estimator and is typically preferable
	# under class imbalance.

	# Optional: pooled within-behavior noise (still PER CELL and per time-bin).
	# This attempts to estimate measurement noise without inflating it due to
	# press/no-press mean shifts.
	if use_within and press_mask is not None and press_mask.shape[0] == Y_trials.shape[0]:
		m1 = press_mask.astype(bool)
		m0 = ~m1
		if int(np.sum(m1)) >= 2 and int(np.sum(m0)) >= 2:
			Y1 = Y_trials[m1, ...]
			Y0 = Y_trials[m0, ...]
			v1 = np.var(Y1, axis=0, ddof=0)
			v0 = np.var(Y0, axis=0, ddof=0)
			n1 = float(Y1.shape[0])
			n0 = float(Y0.shape[0])
			vpool = (n1 * v1 + n0 * v0) / max((n1 + n0), 1.0)
			sigma_t = np.sqrt(vpool)
			sigma_mode = "within_behavior_pooled[n]"
	if str(SIGMA_AGG).lower() == "mean":
		sigma_cells = sigma_t.mean(axis=1)
	else:
		sigma_cells = np.sqrt((sigma_t ** 2).mean(axis=1))
	return sigma_cells.astype(float), sigma_t.astype(float), str(sigma_mode)


def compute_trial_average(Y_trials: np.ndarray) -> np.ndarray:
	"""Mean across trials -> (n_cells, T)."""
	if Y_trials.ndim != 3:
		raise ValueError("Y_trials must have shape (n_trials,n_cells,T)")
	return np.mean(Y_trials, axis=0).astype(float)


def save_paired_heatmaps(
	*,
	Y_mean: np.ndarray,
	sigma_t: np.ndarray,
	t_sec: np.ndarray,
	out_path: Path,
	title_left: str,
	title_right: str,
) -> None:
	"""Save a 2-panel figure: mean activity and sigma(t)."""
	if Y_mean.ndim != 2 or sigma_t.ndim != 2:
		raise ValueError("Y_mean and sigma_t must be 2D (n_cells,T)")
	if Y_mean.shape != sigma_t.shape:
		raise ValueError("Y_mean and sigma_t must have same shape")
	if int(t_sec.size) != int(Y_mean.shape[1]):
		raise ValueError("t_sec length must match T")

	vmin_y = float(np.quantile(Y_mean, 0.01))
	vmax_y = float(np.quantile(Y_mean, 0.99))
	vmin_s = float(np.quantile(sigma_t, 0.01))
	vmax_s = float(np.quantile(sigma_t, 0.99))

	fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True, sharey=True)
	ax[0].imshow(
		Y_mean,
		cmap=str(HEATMAP_CMAP),
		aspect="auto",
		interpolation="nearest",
		vmin=vmin_y,
		vmax=vmax_y,
		extent=[float(t_sec[0]), float(t_sec[-1]), 1, int(Y_mean.shape[0])],
		origin="lower",
	)
	ax[0].set_title(title_left)
	ax[0].set_xlabel("time (s) from cue onset")
	ax[0].set_ylabel("cells")
	ax[0].set_xticks([])
	ax[0].set_yticks([])

	ax[1].imshow(
		sigma_t,
		cmap=str(HEATMAP_CMAP),
		aspect="auto",
		interpolation="nearest",
		vmin=vmin_s,
		vmax=vmax_s,
		extent=[float(t_sec[0]), float(t_sec[-1]), 1, int(sigma_t.shape[0])],
		origin="lower",
	)
	ax[1].set_title(title_right)
	ax[1].set_xlabel("time (s) from cue onset")
	ax[1].set_xticks([])
	ax[1].set_yticks([])

	for a in ax:
		a.spines["top"].set_visible(False)
		a.spines["right"].set_visible(False)

	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_path, dpi=200)
	plt.close(fig)


# -------------------- bGPFA (mgplvm-pytorch) --------------------


def _bgpfa_import():
	"""Import mgplvm + torch lazily, so the script still works without them."""
	try:
		import torch  # type: ignore
		import mgplvm as mgp  # type: ignore
		return torch, mgp
	except Exception:
		return None


def fit_bgpfa(
	Y_trials: np.ndarray,
	*,
	sigma_cells: np.ndarray,
) -> tuple[object, np.ndarray, np.ndarray]:
	"""Fit mgplvm bGPFA (Gaussian likelihood) and return model + latents.

	Returns
	-------
	mod : fitted mgplvm model
	lat_mu : (n_trials, T, d_fit) posterior mean latents
	order : (d_fit,) indices sorting dims by decreasing ARD scale
	"""
	imp = _bgpfa_import()
	if imp is None:
		raise ImportError("mgplvm/torch not available (pip install mgplvm-pytorch)")
	torch, mgp = imp

	if Y_trials.ndim != 3:
		raise ValueError("Y_trials must have shape (n_trials,n_cells,T)")
	ntrials, n_cells, T = (int(Y_trials.shape[0]), int(Y_trials.shape[1]), int(Y_trials.shape[2]))
	if ntrials < 2 or n_cells < 1 or T < 2:
		raise ValueError("need >=2 trials, >=1 cell, >=2 time bins")

	device = mgp.utils.get_device()
	data = torch.tensor(Y_trials, dtype=torch.get_default_dtype()).to(device)
	fit_ts = torch.tensor(np.arange(T), dtype=torch.get_default_dtype())[None, None, :].to(device)

	sig = np.maximum(np.asarray(sigma_cells, dtype=float) * float(SIGMA_SCALE), 1e-3)
	lik = mgp.likelihoods.Gaussian(
		n_cells,
		sigma=torch.tensor(sig, dtype=torch.get_default_dtype()),
		learn_sigma=False,
	)
	manif = mgp.manifolds.Euclid(T, int(D_FIT))
	var_dist = mgp.rdist.GP_circ(manif, T, ntrials, fit_ts, _scale=1, ell=float(ELL0_BINS))
	lprior = mgp.lpriors.Null(manif)

	mod = mgp.models.Lvgplvm(
		n_cells,
		T,
		int(D_FIT),
		ntrials,
		var_dist,
		lprior,
		lik,
		Y=Y_trials,
		learn_scale=False,
		ard=True,
		rel_scale=float(RHO),
	).to(device)

	def cb(mod_cb, i, loss):
		if int(i) % int(PRINT_EVERY) == 0:
			sd = mod_cb.obs.dim_scale.detach().cpu().numpy().flatten().astype(float)
			sd = np.log(np.maximum(sd, 1e-12))
			sd = sd[np.argsort(-sd)]
			print("iter:", int(i), "loss:", float(loss), "log scales:", np.round(sd[: min(6, sd.size)], 2))

	train_ps = mgp.crossval.training_params(
		max_steps=int(MAX_STEPS),
		n_mc=int(N_MC),
		lrate=float(LRATE),
		callback=cb,
		print_every=np.nan,
	)
	_ = mgp.crossval.train_model(mod, data, train_ps)

	lat_mu = mod.lat_dist.lat_mu.detach().cpu().numpy().astype(float)  # (n_trials,T,d_fit)
	dim_scales = mod.obs.dim_scale.detach().cpu().numpy().flatten().astype(float)
	order = np.argsort(-dim_scales)
	return mod, lat_mu, order.astype(int)


def plot_bgpfa_logsd_vs_latent_mean_scale(
	mod: object,
	*,
	title: str = "bGPFA ARD diagnostic",
	out_path: Path | None = None,
	dpi: int = 220,
) -> None:
	"""Replicate the Jensen & Kao diagnostic: log(s_d) vs latent mean scale.

	- x-axis: log prior ARD scales s_d (from `mod.obs.dim_scale`)
	- y-axis: magnitude of variational latent mean (defaults to `mod.lat_dist.nu` if present,
	  otherwise falls back to `mod.lat_dist.lat_mu`)

	This is a quick way to see which dimensions are informative (top-right) vs discarded.
	"""
	try:
		dim_scales = mod.obs.dim_scale.detach().cpu().numpy().flatten().astype(float)
	except Exception as e:
		print("ARD diagnostic skipped: could not read mod.obs.dim_scale (", e, ")")
		return

	# Prefer `nu` (used in the tutorial) if available; otherwise use posterior mean latents.
	lat = None
	try:
		lat = mod.lat_dist.nu.detach().cpu().numpy().astype(float)
	except Exception:
		try:
			lat = mod.lat_dist.lat_mu.detach().cpu().numpy().astype(float)
		except Exception as e:
			print("ARD diagnostic skipped: could not read mod.lat_dist.nu or lat_mu (", e, ")")
			return

	# Compute per-dimension magnitude by averaging across trials and time.
	# Expected shapes:
	# - nu:    (n_trials, d_fit, T)  (common)
	# - lat_mu:(n_trials, T, d_fit)  (what we already use elsewhere)
	if lat.ndim != 3:
		print("ARD diagnostic skipped: unexpected latent shape", lat.shape)
		return

	# Heuristic: pick the axis that matches d_fit == len(dim_scales).
	D = int(dim_scales.size)
	if D < 1:
		print("ARD diagnostic skipped: empty dim_scales")
		return
	axis_candidates = [i for i, s in enumerate(lat.shape) if int(s) == D]
	if not axis_candidates:
		# Fallback: assume last axis is D (lat_mu convention)
		d_axis = 2
	else:
		d_axis = int(axis_candidates[0])

	# Move dimension axis to 1 => (n_trials, D, Tlike)
	if d_axis == 1:
		lat_d = lat
	elif d_axis == 2:
		lat_d = np.transpose(lat, (0, 2, 1))
	else:
		lat_d = np.transpose(lat, (1, 0, 2))
	# Now compute magnitude across trials and time.
	nus = np.sqrt(np.mean(lat_d**2, axis=(0, 2))).astype(float)  # (D,)

	log_sd = np.log(np.maximum(dim_scales, 1e-12)).astype(float)
	finite = np.isfinite(log_sd) & np.isfinite(nus)
	if int(np.sum(finite)) < 1:
		print("ARD diagnostic skipped: no finite points to plot")
		return

	fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
	ax.scatter(log_sd[finite], nus[finite], c="k", marker="x", s=60)
	ax.set_xlabel("log(s_d)")
	ax.set_ylabel("latent mean scale")
	ax.set_title(str(title))
	# Make sure tiny values still show up.
	ymax = float(np.nanmax(nus[finite]))
	if np.isfinite(ymax) and ymax >= 0:
		ax.set_ylim(bottom=0.0, top=max(1e-12, ymax * 1.05))
	if out_path is not None:
		out_path = Path(out_path)
		out_path.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(out_path, dpi=int(dpi))
		plt.close(fig)
		print("saved:", out_path)
		return
	plt.show()


def save_bgpfa_mean_trajectories_2d(
	*,
	mu_press: np.ndarray | None,
	mu_nopress: np.ndarray | None,
	order: np.ndarray,
	t_sec: np.ndarray,
	out_path: Path,
	title: str,
	press_color: str,
	nopress_color: str,
	dpi: int = 220,
) -> None:
	"""Export a 2D plot of the condition-mean trajectories in latent1 vs latent2."""
	idx = np.asarray(order, dtype=int)[:2] if int(np.asarray(order).size) >= 2 else np.array([0, 1], dtype=int)
	if int(idx.size) != 2:
		print("mean traj 2D skipped: need >=2 dims")
		return
	use_time = int(np.asarray(t_sec).size) == (int(mu_press.shape[0]) if mu_press is not None else int(mu_nopress.shape[0]) if mu_nopress is not None else 0)
	if (mu_press is None) and (mu_nopress is None):
		print("mean traj 2D skipped: both means are None")
		return

	tt = np.asarray(t_sec, dtype=float)
	norm = plt.Normalize(float(tt.min()), float(tt.max())) if (use_time and tt.size > 1) else None

	fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
	ax.set_title(str(title))
	ax.set_xlabel("latent dim 1")
	ax.set_ylabel("latent dim 2")
	ax.set_xticks([])
	ax.set_yticks([])
	for s in ["top", "right"]:
		ax.spines[s].set_visible(False)

	sc_for_cbar = None

	def _plot(mu: np.ndarray | None, line_color: str, label: str):
		nonlocal sc_for_cbar
		if mu is None:
			return
		m = np.asarray(mu, dtype=float)[:, idx]
		ax.plot(m[:, 0], m[:, 1], color=str(line_color), linewidth=1.4, label=str(label))
		if norm is not None and use_time:
			sc = ax.scatter(
				m[:, 0],
				m[:, 1],
				c=tt,
				cmap="viridis",
				norm=norm,
				s=22,
				alpha=0.95,
				linewidths=0,
			)
			# Keep a single mappable for colorbar.
			if sc_for_cbar is None:
				sc_for_cbar = sc

	_plot(mu_press, press_color, "press")
	_plot(mu_nopress, nopress_color, "no_press")
	if (mu_press is not None) or (mu_nopress is not None):
		ax.legend(frameon=False)
	if sc_for_cbar is not None:
		cbar = fig.colorbar(sc_for_cbar, ax=ax, fraction=0.05, pad=0.02)
		cbar.set_label("time (s)")
		lo, hi = float(tt.min()), float(tt.max())
		cand = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 3.5, 4.0], dtype=float)
		ticks = cand[(cand >= lo - 1e-9) & (cand <= hi + 1e-9)]
		if ticks.size >= 2:
			cbar.set_ticks(ticks.tolist())

	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_path, dpi=int(dpi))
	plt.close(fig)
	print("saved:", out_path)


def export_bgpfa_latents_npz(
	*,
	out_path: Path,
	lat_mu: np.ndarray,
	order: np.ndarray,
	t_sec: np.ndarray,
	trial_nums: list[int],
	press_mask: np.ndarray,
	trial_type: np.ndarray | None = None,
	behavior: np.ndarray | None = None,
	rat_id: int | None = None,
	cell_ids: list[int] | None = None,
	condition: str | None = None,
	sigma_cells: np.ndarray | None = None,
	sigma_scale: float | None = None,
	sigma_within_behavior: bool | None = None,
	sigma_mode: str | None = None,
	model_info: dict[str, object] | None = None,
	compress: bool = True,
) -> None:
	"""Export bGPFA latents and metadata to a single NPZ file.

	This is intended for downstream decoding / feature scoring on a fixed latent cloud.
	"""
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	payload: dict[str, object] = {
		"lat_mu": np.asarray(lat_mu, dtype=float),
		"order": np.asarray(order, dtype=int),
		"t_sec": np.asarray(t_sec, dtype=float),
		"trial_nums": np.asarray(trial_nums, dtype=int),
		"press_mask": np.asarray(press_mask, dtype=bool),
	}
	if trial_type is not None:
		payload["trial_type"] = np.asarray(trial_type, dtype=int)
	if behavior is not None:
		payload["behavior"] = np.asarray(behavior, dtype=int)
	if rat_id is not None:
		payload["rat_id"] = np.asarray(int(rat_id), dtype=int)
		payload["rat_id_trials"] = np.full((int(np.asarray(trial_nums).size),), int(rat_id), dtype=int)
	if cell_ids is not None:
		payload["cell_ids"] = np.asarray(cell_ids, dtype=int)
		if rat_id is not None:
			payload["cell_rat_id"] = np.full((int(np.asarray(cell_ids).size),), int(rat_id), dtype=int)
	if condition is not None:
		# store as a 0-d object scalar so round-trips are safe
		cond = np.empty((), dtype=object)
		cond[()] = str(condition)
		payload["condition"] = cond
	if sigma_cells is not None:
		payload["sigma_cells"] = np.asarray(sigma_cells, dtype=float)
	if sigma_scale is not None:
		payload["sigma_scale"] = np.asarray(float(sigma_scale), dtype=float)
	if sigma_within_behavior is not None:
		payload["sigma_within_behavior"] = np.asarray(bool(sigma_within_behavior), dtype=bool)
	if sigma_mode is not None:
		m = np.empty((), dtype=object)
		m[()] = str(sigma_mode)
		payload["sigma_mode"] = m
	if model_info:
		# Store as a 0-d object array containing the dict (survives NPZ round-trips).
		obj = np.empty((), dtype=object)
		obj[()] = dict(model_info)
		payload["model_info"] = obj
		# Backward/compat convenience: also store per-key info_* scalars.
		for k, v in model_info.items():
			vv = np.empty((), dtype=object)
			vv[()] = v
			payload[f"info_{k}"] = vv

	if bool(compress):
		np.savez_compressed(out_path, **payload)
	else:
		np.savez(out_path, **payload)
	print("saved:", out_path)


def condition_mean_trajectories(
	lat_mu: np.ndarray,
	*,
	press_mask: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
	"""Compute press/no-press mean latent trajectories.

	Returns (mu_press, mu_nopress) each with shape (T,d_fit), or None if missing.
	"""
	pm = np.asarray(press_mask, dtype=bool)
	if lat_mu.ndim != 3 or int(pm.size) != int(lat_mu.shape[0]):
		raise ValueError("press_mask must match n_trials")
	mu_press = np.mean(lat_mu[pm, ...], axis=0) if int(np.sum(pm)) > 0 else None
	mu_nopress = np.mean(lat_mu[~pm, ...], axis=0) if int(np.sum(~pm)) > 0 else None
	return mu_press, mu_nopress


def show_bgpfa_3d_widget(
	lat_mu: np.ndarray,
	*,
	order: np.ndarray,
	t_sec: np.ndarray,
	mu_press: np.ndarray | None,
	mu_nopress: np.ndarray | None,
	title: str,
) -> None:
	"""3D widget: grayscale latent point cloud + condition mean trajectories.

	- Point cloud: all (trial,time) posterior-mean latent points, shown in grayscale.
	- Condition means: press/no-press mean trajectories shown as thin blue/pink lines,
	  with viridis-colored points indicating time (with a time colorbar).
	"""
	ntrials, T, dfit = (int(lat_mu.shape[0]), int(lat_mu.shape[1]), int(lat_mu.shape[2]))
	if dfit < 3:
		print("bGPFA widget: need >=3 latents; got", dfit)
		return
	idx = order[:3] if int(order.size) >= 3 else np.arange(3, dtype=int)
	X = lat_mu[:, :, idx].reshape(ntrials * T, 3)
	tt = np.asarray(t_sec, dtype=float)
	use_time = int(tt.size) == int(T)
	norm = plt.Normalize(float(tt.min()), float(tt.max())) if use_time else None

	try:
		from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
	except Exception:
		pass

	fig = plt.figure(figsize=(7.6, 5.8))
	ax = fig.add_subplot(111, projection="3d")
	ax.scatter(
		X[:, 0],
		X[:, 1],
		X[:, 2],
		c="0.45",
		s=float(BGPFA_POINT_SIZE),
		alpha=float(BGPFA_POINT_ALPHA),
		linewidths=0,
	)

	def _plot_mu(mu: np.ndarray | None, color: str, label: str):
		if mu is None:
			return None
		m = mu[:, idx]
		ax.plot(m[:, 0], m[:, 1], m[:, 2], color=color, linewidth=1.4, label=label)
		if use_time and norm is not None:
			return ax.scatter(
				m[:, 0],
				m[:, 1],
				m[:, 2],
				c=tt,
				cmap="viridis",
				norm=norm,
				s=22,
				alpha=0.95,
				linewidths=0,
			)
		return None

	sc = _plot_mu(mu_press, str(BGPFA_PRESS_COLOR), "press")
	if sc is None:
		sc = _plot_mu(mu_nopress, str(BGPFA_NOPRESS_COLOR), "no_press")
	else:
		_plot_mu(mu_nopress, str(BGPFA_NOPRESS_COLOR), "no_press")

	if sc is not None:
		cbar = fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.03)
		cbar.set_label("time (s)")
		# Keep ticks reasonably sparse.
		lo, hi = float(tt.min()), float(tt.max())
		cand = np.array([-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 3.5, 4.0], dtype=float)
		ticks = cand[(cand >= lo - 1e-9) & (cand <= hi + 1e-9)]
		if ticks.size >= 2:
			cbar.set_ticks(ticks.tolist())

	ax.set_title(title)
	ax.set_xlabel("latent dim 1")
	ax.set_ylabel("latent dim 2")
	ax.set_zlabel("latent dim 3")
	ax.set_xticks([])
	ax.set_yticks([])
	ax.set_zticks([])
	if mu_press is not None or mu_nopress is not None:
		ax.legend(frameon=False)
	plt.show()


# -------------------- Factor analysis (optional baseline) --------------------


def _fa_import():
	try:
		from sklearn.decomposition import FactorAnalysis  # type: ignore
		return FactorAnalysis
	except Exception:
		return None


def fit_factor_analysis_scores(
	Y_trials: np.ndarray,
	*,
	n_components: int,
) -> tuple[np.ndarray, np.ndarray]:
	"""Fit FA on (trial,time) samples and return scores.

	Parameters
	----------
	Y_trials : (n_trials, n_cells, T)

	Returns
	-------
	scores : (n_trials, T, n_components)
	order : (n_components,) indices sorting components by decreasing score variance
	"""
	if Y_trials.ndim != 3 or int(Y_trials.shape[0]) < 1 or int(Y_trials.shape[1]) < 1:
		raise ValueError("Y_trials must have shape (n_trials,n_cells,T)")
	FactorAnalysis = _fa_import()
	if FactorAnalysis is None:
		raise ImportError("scikit-learn not available (pip install scikit-learn)")

	ntrials, n_cells, T = (int(Y_trials.shape[0]), int(Y_trials.shape[1]), int(Y_trials.shape[2]))
	nc = int(max(1, min(n_components, n_cells)))
	Y_flat = np.transpose(Y_trials, (0, 2, 1)).reshape(ntrials * T, n_cells)  # (samples, features)

	fa = FactorAnalysis(n_components=nc, random_state=0)
	X = fa.fit_transform(Y_flat)  # (samples, nc)
	X3 = X.reshape(ntrials, T, nc)
	var = np.var(X, axis=0, ddof=0)
	order = np.argsort(-var)
	return X3.astype(float), order.astype(int)


def show_fa_3d_widget(
	scores: np.ndarray,
	*,
	order: np.ndarray,
	t_sec: np.ndarray,
	title: str,
) -> None:
	"""Interactive 3D scatter of top-3 FA score dimensions."""
	if scores.ndim != 3:
		raise ValueError("scores must have shape (n_trials,T,n_components)")
	ntrials, T, nc = (int(scores.shape[0]), int(scores.shape[1]), int(scores.shape[2]))
	if nc < 3:
		print("FA widget: need >=3 components; got", nc)
		return

	idx = order[:3] if int(order.size) >= 3 else np.arange(3, dtype=int)
	X = scores[:, :, idx].reshape(ntrials * T, 3)
	colors = np.tile(np.asarray(t_sec, dtype=float), int(ntrials)) if int(t_sec.size) == T else None

	try:
		from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
	except Exception:
		pass

	fig = plt.figure(figsize=(7.2, 5.6))
	ax = fig.add_subplot(111, projection="3d")
	ax.scatter(
		X[:, 0],
		X[:, 1],
		X[:, 2],
		c=colors,
		cmap="viridis" if colors is not None else None,
		s=float(FA_POINT_SIZE),
		alpha=float(FA_POINT_ALPHA),
		linewidths=0,
	)
	ax.set_title(title)
	ax.set_xlabel(f"FA dim {int(idx[0]) + 1}")
	ax.set_ylabel(f"FA dim {int(idx[1]) + 1}")
	ax.set_zlabel(f"FA dim {int(idx[2]) + 1}")
	ax.set_xticks([])
	ax.set_yticks([])
	ax.set_zticks([])

	plt.show()


# -------------------- Tensor building --------------------


def build_single_trial_tensor(
	df: pd.DataFrame,
	*,
	rat_id: int,
	trial_num: int,
	schema: CsvSchema,
) -> tuple[np.ndarray, list[int]]:
	"""Build Y with shape (1, n_cells, T) for one (rat_id, trial_num).

	Cells are included only if they have that trial.
	If duplicates exist for a cell, they are averaged.
	"""
	use = df[(df["rat_id"] == int(rat_id)) & (df["trial_num"] == int(trial_num))].copy()
	if use.empty:
		return np.zeros((0, 0, int(schema.n_bins)), dtype=float), []

	grp = use.groupby("cell_id", sort=True)[schema.bin_cols].mean()
	cell_ids = [int(x) for x in grp.index.values.tolist()]
	Y_cells_T = grp.to_numpy(dtype=float)  # (n_cells, T)
	Y = Y_cells_T[None, :, :]  # (1, n_cells, T)
	return Y, cell_ids


def build_trial_range_tensor(
	df: pd.DataFrame,
	*,
	rat_id: int,
	trial_min: int,
	trial_max: int,
	schema: CsvSchema,
	require_complete_cells: bool = True,
) -> tuple[np.ndarray, list[int], list[int]]:
	"""Build Y with shape (n_trials, n_cells, T) for a trial range.

	If `require_complete_cells` is True, keeps only cells with all trials that are
	present in the requested range (after any upstream filtering, e.g. DS_TRIAL_TYPE).
	Otherwise, uses the intersection of trials available across all cells.
	"""
	use = df[(df["rat_id"] == int(rat_id)) & (df["trial_num"] >= int(trial_min)) & (df["trial_num"] <= int(trial_max))].copy()
	if use.empty:
		return np.zeros((0, 0, int(schema.n_bins)), dtype=float), [], []

	# IMPORTANT: If the caller has filtered rows (e.g. DS_TRIAL_TYPE == plus/minus),
	# then only a subset of trial numbers may remain within [trial_min, trial_max].
	# We therefore define the target trial set as the trials that are actually present
	# in `use`, rather than forcing completeness over the full contiguous range.
	desired_trials = sorted([int(x) for x in use["trial_num"].unique().tolist()])
	grp = use.groupby(["cell_id", "trial_num"], sort=True)[schema.bin_cols].mean()  # (cell, trial) -> bins

	cell_ids_all = sorted([int(x) for x in grp.index.get_level_values(0).unique().tolist()])
	trial_nums_all = sorted([int(x) for x in grp.index.get_level_values(1).unique().tolist()])
	if not cell_ids_all or not trial_nums_all:
		return np.zeros((0, 0, int(schema.n_bins)), dtype=float), [], []

	if require_complete_cells:
		trial_counts = grp.reset_index().groupby("cell_id")["trial_num"].nunique()
		cell_ids = sorted([int(cid) for cid, k in trial_counts.items() if int(k) == len(desired_trials)])
		trial_nums = desired_trials
		if not cell_ids:
			return np.zeros((0, 0, int(schema.n_bins)), dtype=float), [], []
	else:
		# intersection of available trials across all cells
		per_cell_trials = grp.reset_index().groupby("cell_id")["trial_num"].apply(lambda s: set(int(x) for x in s.values))
		common_trials = set(desired_trials)
		for s in per_cell_trials.values:
			common_trials &= s
		trial_nums = sorted([int(x) for x in common_trials])
		cell_ids = cell_ids_all
		if not trial_nums:
			return np.zeros((0, 0, int(schema.n_bins)), dtype=float), [], []

	mat = grp.unstack("trial_num").reindex(cell_ids)
	Y = np.stack([mat.xs(tn, axis=1, level=1).to_numpy(dtype=float) for tn in trial_nums], axis=0)
	return Y, trial_nums, cell_ids


def slice_time_window(
	Y: np.ndarray,
	t_sec: np.ndarray,
	*,
	tmin_sec: float | None,
	tmax_sec: float | None,
) -> tuple[np.ndarray, np.ndarray]:
	"""Slice Y along time to an inclusive [tmin_sec, tmax_sec] window."""
	if Y.size == 0:
		return Y, t_sec
	idx = np.arange(int(t_sec.size), dtype=int)
	if tmin_sec is not None:
		idx = idx[t_sec[idx] >= float(tmin_sec)]
	if tmax_sec is not None:
		idx = idx[t_sec[idx] <= float(tmax_sec)]
	if idx.size < 2:
		return Y, t_sec
	return Y[..., idx], t_sec[idx]


# -------------------- Main --------------------


def main() -> None:
	import sys

	args = [Path(p) for p in sys.argv[1:]]
	if len(args) != 1:
		print("usage: python bgpfaRangeTrial.py <csv_file>")
		return

	schema = CsvSchema(n_bins=int(CSV_N_BINS))
	tp = TimeParams(bin_ms=float(BIN_MS), time_start_sec=float(TIME_START_SEC))

	df = read_neuro_csv(args[0], schema)
	df = filter_by_trial_type(df, DS_TRIAL_TYPE)
	df = assign_cell_ids(df)

	# NOTE: `cell_id` is defined *within* rat by trial-num resets.
	# Therefore, total unique cells in a multi-rat CSV must be counted as (rat_id, cell_id) pairs.
	cell_pairs = df[["rat_id", "cell_id"]].drop_duplicates()
	cells_total = int(len(cell_pairs))
	cells_for_rat = int(df.loc[df["rat_id"] == int(RAT_ID), "cell_id"].nunique())
	rat_cell_counts = (
		cell_pairs.groupby("rat_id", sort=True)["cell_id"].nunique().sort_index()
	)  # rat_id -> n_cells
	rat_cell_counts_str = " | ".join([f"{int(r)}={int(k)}" for r, k in rat_cell_counts.items()])

	print(f"loaded: {args[0]}")
	print(f"rows: {len(df)} | rats: {df['rat_id'].nunique()} | cells: {cells_total}")
	print(f"cells by rat: {rat_cell_counts_str}")
	print(f"binning: n_bins={schema.n_bins} | bin_ms={BIN_MS} | time_start_sec={TIME_START_SEC}")

	def _infer_condition_from_filename(p: Path) -> str:
		"""Best-effort tag for stress/control grouping.

		Common patterns in this repo: *_con_* (control) and *_str_* (stress).
		"""
		s = str(p.stem).lower()
		if "_con" in s or "con_" in s or "control" in s:
			return "control"
		if "_str" in s or "str_" in s or "stress" in s:
			return "stress"
		return "unknown"

	def _beh_label(v: int) -> str:
		return "press" if int(v) > 0 else "no_press"

	if MODE == "single_trial":
		beh_rows = df[(df["rat_id"] == int(RAT_ID)) & (df["trial_num"] == int(TRIAL_NUM))]
		beh_val = int(beh_rows["behavior"].max()) if len(beh_rows) else 0
		Y, cell_ids = build_single_trial_tensor(df, rat_id=int(RAT_ID), trial_num=int(TRIAL_NUM), schema=schema)
		T = int(Y.shape[-1]) if Y.size else int(schema.n_bins)
		t_sec = tp.time_axis(T)
		Yw, tw = slice_time_window(Y, t_sec, tmin_sec=TMIN_SEC, tmax_sec=TMAX_SEC)
		print(
			f"mode: single_trial | rat={RAT_ID} trial={TRIAL_NUM} | trial_type={DS_TRIAL_TYPE} | behavior={_beh_label(beh_val)}"
		)
		print(f"tensor Y: shape={tuple(Y.shape)} (ntrial, ncell, T)")
		print(f"time span: {t_sec[0]:.3f} .. {t_sec[-1]:.3f}")
		print(f"windowed: shape={tuple(Yw.shape)} | span {tw[0]:.3f} .. {tw[-1]:.3f}")
		print(f"cells: {len(cell_ids)}")
		return

	if MODE == "trial_range":
		Y, trial_nums, cell_ids = build_trial_range_tensor(
			df,
			rat_id=int(RAT_ID),
			trial_min=int(TRIAL_MIN),
			trial_max=int(TRIAL_MAX),
			schema=schema,
			require_complete_cells=True,
		)
		if Y.size == 0 or int(Y.shape[0]) < 1 or int(Y.shape[1]) < 1:
			print("no data for requested (rat, trial range) after filtering")
			return

		# Behavior per kept trial (press/no-press) for this rat.
		beh_use = df[
			(df["rat_id"] == int(RAT_ID))
			& (df["trial_num"] >= int(TRIAL_MIN))
			& (df["trial_num"] <= int(TRIAL_MAX))
		]
		trial_type_by_trial = beh_use.groupby("trial_num")["trial_type"].max().to_dict()
		beh_by_trial = beh_use.groupby("trial_num")["behavior"].max().to_dict()
		behavior_vec = np.array([int(beh_by_trial.get(int(tn), 0)) for tn in trial_nums], dtype=int)
		press_mask = np.array([int(beh_by_trial.get(int(tn), 0)) > 0 for tn in trial_nums], dtype=bool)
		trial_type_vec = np.array([int(trial_type_by_trial.get(int(tn), -1)) for tn in trial_nums], dtype=int)
		n_press = int(np.sum(press_mask))
		n_nopress = int(len(trial_nums) - n_press)
		beh_str = f"press={n_press} no_press={n_nopress}"
		if len(trial_nums) > 0:
			beh_str += f" ({100.0 * n_press / float(len(trial_nums)):.1f}% press)"
		T = int(Y.shape[-1]) if Y.size else int(schema.n_bins)
		t_sec = tp.time_axis(T)
		Yw, tw = slice_time_window(Y, t_sec, tmin_sec=TMIN_SEC, tmax_sec=TMAX_SEC)
		if int(Yw.shape[0]) < 2:
			print("trial_range: need >=2 trials to estimate sigma; got", int(Yw.shape[0]))
			return

		Y_mean = compute_trial_average(Yw)  # (n_cells, T)
		sigma_cells, sigma_t, sigma_mode = estimate_sigma_from_trials(
			Yw,
			press_mask=press_mask,
			sigma_within_behavior=bool(SIGMA_WITHIN_BEHAVIOR),
		)
		sigma_cells_scaled = np.maximum(sigma_cells * float(SIGMA_SCALE), 1e-3)
		print(f"mode: trial_range | rat={RAT_ID} trials={TRIAL_MIN}..{TRIAL_MAX} | trial_type={DS_TRIAL_TYPE} | behavior: {beh_str}")
		print(f"tensor Y: shape={tuple(Y.shape)} (ntrial, ncell, T)")
		print(f"time span: {t_sec[0]:.3f} .. {t_sec[-1]:.3f}")
		print(f"windowed: shape={tuple(Yw.shape)} | span {tw[0]:.3f} .. {tw[-1]:.3f}")
		print(f"kept trials: {len(trial_nums)} | kept cells: {len(cell_ids)}")
		print(
			"sigma mode:",
			sigma_mode,
			f"| sigma_scale={float(SIGMA_SCALE):g}",
		)
		print(
			"sigma per cell:",
			f"mean {float(np.mean(sigma_cells_scaled)):.3f}",
			f"sd {float(np.std(sigma_cells_scaled, ddof=0)):.3f}",
			f"min {float(np.min(sigma_cells_scaled)):.3f}",
			f"max {float(np.max(sigma_cells_scaled)):.3f}",
			f"(agg={SIGMA_AGG})",
		)

		out_dir = args[0].parent / "bgpfa_range_trial"
		stem = f"{args[0].stem}_rat{int(RAT_ID)}_trials{int(TRIAL_MIN)}-{int(TRIAL_MAX)}_{str(DS_TRIAL_TYPE).lower()}"
		condition = _infer_condition_from_filename(args[0])

		if SAVE_PAIRED_HEATMAPS:
			out_path = out_dir / f"{stem}_mean_and_sigma.png"
			save_paired_heatmaps(
				Y_mean=Y_mean,
				sigma_t=sigma_t,
				t_sec=tw,
				out_path=out_path,
				title_left="Mean activity (across trials)",
				title_right="Trial-to-trial σ(t)",
			)
			print("saved:", out_path)

		# Optional: bGPFA fit + 3D latent widget with condition means.
		if bool(DO_FIT_BGPFA):
			try:
				print(
					f"bGPFA: fitting on trials={int(Yw.shape[0])}, cells={int(Yw.shape[1])}, T={int(Yw.shape[2])} "
					f"| d_fit={int(D_FIT)} | n_mc={int(N_MC)} | steps={int(MAX_STEPS)}"
				)
				mod, lat_mu, order = fit_bgpfa(Yw, sigma_cells=sigma_cells)
				if bool(EXPORT_BGPFA_LATENTS):
					# Pull a few extra model scalars if present (best-effort).
					model_info: dict[str, object] = {
						"rat_id": int(RAT_ID),
						"trial_min": int(TRIAL_MIN),
						"trial_max": int(TRIAL_MAX),
						"ds_trial_type": str(DS_TRIAL_TYPE),
						"condition": str(condition),
						"sigma_scale": float(SIGMA_SCALE),
						"d_fit": int(D_FIT),
						"ell0_bins": float(ELL0_BINS),
						"rho": float(RHO),
					}
					try:
						ds = mod.obs.dim_scale.detach().cpu().numpy().flatten().astype(float)
						model_info["dim_scale"] = ds
					except Exception:
						pass
					try:
						ell = mod.lat_dist.ell.detach().cpu().numpy().flatten().astype(float)
						model_info["ell_bins"] = ell
					except Exception:
						pass
					export_bgpfa_latents_npz(
						out_path=(out_dir / "models" / f"{stem}_bgpfa_latents.npz"), #models dir
						lat_mu=lat_mu,
						order=order,
						t_sec=tw,
						trial_nums=trial_nums,
						press_mask=press_mask,
						trial_type=trial_type_vec,
						behavior=behavior_vec,
						rat_id=int(RAT_ID),
						cell_ids=cell_ids,
						condition=str(condition),
						sigma_cells=sigma_cells,
						sigma_scale=float(SIGMA_SCALE),
						sigma_within_behavior=bool(SIGMA_WITHIN_BEHAVIOR),
						sigma_mode=str(sigma_mode),
						model_info=model_info,
						compress=bool(LATENTS_EXPORT_COMPRESS),
					)
				if bool(SAVE_BGPFA_ARD_NU_PLOT):
					plot_bgpfa_logsd_vs_latent_mean_scale(
						mod,
						title=f"bGPFA ARD diagnostic (rat {int(RAT_ID)})",
						out_path=(out_dir / f"{stem}_bgpfa_ard_logsd_vs_nu.png"),
						dpi=int(BGPFA_EXPORT_DPI),
					)
				mu_press, mu_nopress = condition_mean_trajectories(lat_mu, press_mask=press_mask)
				if bool(SAVE_BGPFA_MEAN_TRAJ_2D):
					save_bgpfa_mean_trajectories_2d(
						mu_press=mu_press,
						mu_nopress=mu_nopress,
						order=order,
						t_sec=tw,
						out_path=(out_dir / f"{stem}_bgpfa_mean_traj_lat1_vs_lat2.png"),
						title=f"bGPFA mean trajectories (rat {int(RAT_ID)})",
						press_color=str(BGPFA_PRESS_COLOR),
						nopress_color=str(BGPFA_NOPRESS_COLOR),
						dpi=int(BGPFA_EXPORT_DPI),
					)
				if bool(SHOW_BGPFA_WIDGET):
					show_bgpfa_3d_widget(
						lat_mu,
						order=order,
						t_sec=tw,
						mu_press=mu_press,
						mu_nopress=mu_nopress,
						title=f"bGPFA latents (rat {int(RAT_ID)})",
					)
			except ImportError as e:
				print("bGPFA skipped:", e)

		# Optional: FA baseline + interactive 3D point cloud of the projected observations.
		if bool(DO_FIT_FA):
			nc = int(max(3, FA_N_COMPONENTS))
			try:
				scores, order = fit_factor_analysis_scores(Yw, n_components=nc)
				best = (order[:3] + 1).tolist() if int(order.size) >= 3 else [1, 2, 3]
				print(f"FA: fit on {int(Yw.shape[0])} trials × {int(Yw.shape[2])} time bins = {int(Yw.shape[0]) * int(Yw.shape[2])} points")
				print(f"FA: n_components={int(scores.shape[2])} | top3={best} (by score variance)")
				if bool(SHOW_FA_WIDGET):
					show_fa_3d_widget(
						scores,
						order=order,
						t_sec=tw,
						title=f"FA point cloud (rat {int(RAT_ID)})",
					)
			except ImportError as e:
				print("FA skipped:", e)
		return

	raise ValueError(f"Unknown MODE={MODE!r}")


if __name__ == "__main__":
	main()
