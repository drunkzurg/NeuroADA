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
RAT_ID = 5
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
# and pool the variances into a single σ(t) per cell.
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
) -> tuple[np.ndarray, np.ndarray]:
	"""Estimate trial-to-trial variability.

	Parameters
	----------
	Y_trials : array, shape (n_trials, n_cells, T)

	Returns
	-------
	sigma_cells : (n_cells,) aggregated sigma per cell across time
	sigma_t : (n_cells, T) per-time std across trials
	"""
	if Y_trials.ndim != 3 or int(Y_trials.shape[0]) < 2:
		raise ValueError("need Y_trials with >=2 trials to estimate sigma")
	# Default: std across all trials for each cell/time-bin
	sigma_t_all = np.std(Y_trials, axis=0, ddof=0)  # (n_cells, T)
	sigma_t = sigma_t_all

	# Optional: pooled within-behavior noise.
	# This attempts to estimate measurement noise without inflating it due to
	# press/no-press mean shifts.
	if bool(SIGMA_WITHIN_BEHAVIOR) and press_mask is not None and press_mask.shape[0] == Y_trials.shape[0]:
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
	if str(SIGMA_AGG).lower() == "mean":
		sigma_cells = sigma_t.mean(axis=1)
	else:
		sigma_cells = np.sqrt((sigma_t ** 2).mean(axis=1))
	return sigma_cells.astype(float), sigma_t.astype(float)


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
		beh_by_trial = beh_use.groupby("trial_num")["behavior"].max().to_dict()
		press_mask = np.array([int(beh_by_trial.get(int(tn), 0)) > 0 for tn in trial_nums], dtype=bool)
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
		sigma_cells, sigma_t = estimate_sigma_from_trials(Yw, press_mask=press_mask)
		sigma_cells_scaled = np.maximum(sigma_cells * float(SIGMA_SCALE), 1e-3)
		print(f"mode: trial_range | rat={RAT_ID} trials={TRIAL_MIN}..{TRIAL_MAX} | trial_type={DS_TRIAL_TYPE} | behavior: {beh_str}")
		print(f"tensor Y: shape={tuple(Y.shape)} (ntrial, ncell, T)")
		print(f"time span: {t_sec[0]:.3f} .. {t_sec[-1]:.3f}")
		print(f"windowed: shape={tuple(Yw.shape)} | span {tw[0]:.3f} .. {tw[-1]:.3f}")
		print(f"kept trials: {len(trial_nums)} | kept cells: {len(cell_ids)}")
		print(
			"sigma mode:",
			"within_behavior_pooled" if (bool(SIGMA_WITHIN_BEHAVIOR) and int(n_press) >= 2 and int(n_nopress) >= 2) else "all_trials",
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

		if SAVE_PAIRED_HEATMAPS:
			out_dir = args[0].parent / "bgpfa_avg_trial"
			stem = f"{args[0].stem}_rat{int(RAT_ID)}_trials{int(TRIAL_MIN)}-{int(TRIAL_MAX)}_{str(DS_TRIAL_TYPE).lower()}"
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
