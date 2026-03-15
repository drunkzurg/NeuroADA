"""deviationAnalysis.py

Deviation/noise analysis for ONE cell.

Purpose
-------
For a selected rat and trial range, pick ONE cell (defined by trial_num reset
convention) and measure trial-to-trial variability σ(t) over time.

Behavior handling (as requested)
-------------------------------
- Baseline (-1..0s) σ(t) is pooled across behaviors.
- Post-baseline (>=0s) σ(t) is computed separately for press vs no-press.

This avoids aggregating across cells (which can be misleading if cells switch
sign/shape over the task).

CSV schema (headerless rows)
----------------------------
	1=rat_id
	2=unit_id (ignored/deprecated; not used for identity)
	3=trial_num (1..150)
	4=trial_type (DS-=0, DS+=1)
	5=behavior (no press=0, press=1)
	6-105=bins (100 bins, 50 ms each; z-scored)

Run
---
	python deviationAnalysis.py path\\to\\file.csv
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -------------------- User parameters --------------------

CSV_N_BINS = 100
BIN_MS = 50
TIME_START_SEC = -1.0

RAT_ID = 7
TRIAL_MIN = 1
TRIAL_MAX = 50

# Pick ONE cell by the within-rat trial-reset id (1,2,3,...)
CELL_ID = 2

# DS trial-type filter (DS+=plus, DS-=minus)
DS_TRIAL_TYPE: Literal["plus", "minus", "both"] = "plus"

# Optional: slice time window for plotting
TMIN_SEC: float | None = -1.0
TMAX_SEC: float | None = 3.5

# Baseline epoch uses pooled σ(t) across behaviors
BASELINE_TMIN_SEC = -1.0
BASELINE_TMAX_SEC = 0.0  # baseline is [tmin, tmax)

SAVE_FIG = True

# Optional: smooth along time (Gaussian) before any analysis
SMOOTH: bool = True
GAUSS_SIGMA_MS: float = 80.0  # typical 50-100 ms


# -------------------- Config + schema --------------------


@dataclass(frozen=True)
class CsvSchema:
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


# -------------------- Optional smoothing --------------------


def _gaussian_kernel1d(sigma_bins: float, radius_bins: int | None = None) -> np.ndarray:
	"""Create a 1D Gaussian kernel.

	Parameters
	----------
	sigma_bins:
		Gaussian sigma in *bins*.
	radius_bins:
		Kernel radius in bins. Defaults to ceil(3*sigma).
	"""
	sigma_bins = float(sigma_bins)
	if not np.isfinite(sigma_bins) or sigma_bins <= 0:
		return np.array([1.0], dtype=float)
	if radius_bins is None:
		radius_bins = int(np.ceil(3.0 * sigma_bins))
	radius_bins = max(1, int(radius_bins))
	x = np.arange(-radius_bins, radius_bins + 1, dtype=float)
	k = np.exp(-(x * x) / (2.0 * sigma_bins * sigma_bins))
	k /= float(np.sum(k))
	return k.astype(float)


def _smooth_gaussian_last_axis(Y: np.ndarray, *, sigma_bins: float) -> np.ndarray:
	"""Gaussian-smooth an array along the last axis using edge padding."""
	if Y.size == 0:
		return Y
	k = _gaussian_kernel1d(float(sigma_bins))
	if int(k.size) <= 1:
		return Y
	pad = int((k.size - 1) // 2)
	orig_shape = Y.shape
	T = int(orig_shape[-1])
	flat = Y.reshape(-1, T)
	flat_pad = np.pad(flat, ((0, 0), (pad, pad)), mode="edge")
	# Convolve each row (vectorized over rows)
	out = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, flat_pad)
	return out.reshape(orig_shape).astype(float)


# -------------------- Reading + validation --------------------


def read_neuro_csv(csv_path: Path, schema: CsvSchema) -> pd.DataFrame:
	csv_path = Path(csv_path)
	usecols = list(range(int(schema.expected_ncols)))
	df = pd.read_csv(
		csv_path,
		header=None,
		names=schema.all_cols,
		usecols=usecols,
		low_memory=False,
	)
	_validate_df(df, schema)
	return df


def _validate_df(df: pd.DataFrame, schema: CsvSchema) -> None:
	# Coerce required integer fields
	for c in ["rat_id", "unit_id", "trial_num", "trial_type", "behavior"]:
		df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
	# Coerce bins
	for c in schema.bin_cols:
		df[c] = pd.to_numeric(df[c], errors="raise").astype(float)


# -------------------- Semantics helpers --------------------


def filter_by_trial_type(df: pd.DataFrame, mode: str) -> pd.DataFrame:
	mode = str(mode).strip().lower()
	if mode in {"plus", "ds+", "+", "1"}:
		return df[df["trial_type"] == 1]
	if mode in {"minus", "ds-", "-", "0"}:
		return df[df["trial_type"] == 0]
	return df


def assign_cell_ids(df: pd.DataFrame) -> pd.DataFrame:
	"""Assign within-rat cell_id using trial_num reset semantics.

	A new cell block starts whenever trial_num decreases (wrap/reset).
	We intentionally ignore unit_id.
	"""
	df = df.sort_index().copy()
	df["cell_id"] = 0
	for rat_id, grp in df.groupby("rat_id"):
		idx = grp.index
		tn = grp["trial_num"].to_numpy(dtype=int)
		starts = np.zeros(int(tn.size), dtype=int)
		if tn.size > 0:
			starts[0] = 1
			starts[1:] = (tn[1:] <= tn[:-1]).astype(int)
		df.loc[idx, "cell_id"] = np.cumsum(starts).astype(int)
	return df


def slice_time_window(
	Y: np.ndarray,
	t_sec: np.ndarray,
	*,
	tmin_sec: float | None,
	tmax_sec: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Slice Y[...,T] and t_sec to inclusive [tmin_sec, tmax_sec]."""
	if Y.size == 0:
		idx = np.arange(int(t_sec.size), dtype=int)
		return Y, t_sec, idx
	idx = np.arange(int(t_sec.size), dtype=int)
	if tmin_sec is not None:
		idx = idx[t_sec[idx] >= float(tmin_sec)]
	if tmax_sec is not None:
		idx = idx[t_sec[idx] <= float(tmax_sec)]
	if idx.size < 2:
		idx = np.arange(int(t_sec.size), dtype=int)
		return Y, t_sec, idx
	return Y[..., idx], t_sec[idx], idx


def build_trial_range_tensor(
	df: pd.DataFrame,
	*,
	rat_id: int,
	trial_min: int,
	trial_max: int,
	schema: CsvSchema,
	require_complete_cells: bool = True,
) -> tuple[np.ndarray, list[int], list[int]]:
	"""Build Y with shape (n_trials, n_cells, T) for the requested window.

	Completeness is defined over the trial numbers actually present after upstream
	filtering (e.g. DS_TRIAL_TYPE), within [trial_min, trial_max].
	"""
	use = df[(df["rat_id"] == int(rat_id)) & (df["trial_num"] >= int(trial_min)) & (df["trial_num"] <= int(trial_max))].copy()
	if use.empty:
		return np.zeros((0, 0, int(schema.n_bins)), dtype=float), [], []

	desired_trials = sorted([int(x) for x in use["trial_num"].unique().tolist()])
	grp = use.groupby(["cell_id", "trial_num"], sort=True)[schema.bin_cols].mean()

	cell_ids_all = sorted([int(x) for x in grp.index.get_level_values(0).unique().tolist()])
	if not cell_ids_all or not desired_trials:
		return np.zeros((0, 0, int(schema.n_bins)), dtype=float), [], []

	if require_complete_cells:
		trial_counts = grp.reset_index().groupby("cell_id")["trial_num"].nunique()
		cell_ids = sorted([int(cid) for cid, k in trial_counts.items() if int(k) == len(desired_trials)])
		trial_nums = desired_trials
		if not cell_ids:
			return np.zeros((0, 0, int(schema.n_bins)), dtype=float), [], []
	else:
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


# -------------------- Deviation analysis (single cell) --------------------


def _sigma_t_1d(y_trials_T: np.ndarray) -> np.ndarray:
	"""Std across trials for a single cell: input (n_trials,T) -> (T,)."""
	if y_trials_T.ndim != 2 or int(y_trials_T.shape[0]) < 1:
		return np.zeros((int(y_trials_T.shape[1]) if y_trials_T.ndim == 2 else 0,), dtype=float)
	return np.std(y_trials_T, axis=0, ddof=0).astype(float)


def deviation_analysis_single_cell(
	*,
	Y_trials: np.ndarray,
	press_mask: np.ndarray,
	cell_index: int,
	t_sec: np.ndarray,
	out_dir: Path,
	stem: str,
) -> None:
	"""Compute σ(t) for one cell; baseline pooled, post-baseline split by behavior."""
	# Extract trials x time for this cell
	y = Y_trials[:, int(cell_index), :]  # (n_trials, T)

	base_idx = np.where((t_sec >= float(BASELINE_TMIN_SEC)) & (t_sec < float(BASELINE_TMAX_SEC)))[0]

	# σ(t) curves
	sigma_base = _sigma_t_1d(y)
	sigma_press = _sigma_t_1d(y[press_mask, :])
	sigma_nopress = _sigma_t_1d(y[~press_mask, :])

	# Baseline pooled override
	if base_idx.size > 0:
		sigma_press[base_idx] = sigma_base[base_idx]
		sigma_nopress[base_idx] = sigma_base[base_idx]

	fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.2), constrained_layout=True)
	if base_idx.size > 0:
		ax.axvspan(float(t_sec[base_idx[0]]), float(t_sec[base_idx[-1]]), color="#dddddd", alpha=0.6, lw=0)
	ax.plot(t_sec, sigma_press, color="#1b9e77", lw=1.8, label="press σ(t) (baseline pooled)")
	ax.plot(t_sec, sigma_nopress, color="#d95f02", lw=1.8, label="no-press σ(t) (baseline pooled)")
	ax.axvline(float(BASELINE_TMAX_SEC), color="#111111", lw=0.8, alpha=0.6)
	ax.set_xlim(float(t_sec[0]), float(t_sec[-1]))
	ax.set_xlabel("time (s) from cue onset")
	ax.set_ylabel("σ (across trials)")
	ax.set_title("Deviation / noise over time (single cell)")
	ax.spines["top"].set_visible(False)
	ax.spines["right"].set_visible(False)
	ax.legend(frameon=False)

	if SAVE_FIG:
		out_dir.mkdir(parents=True, exist_ok=True)
		out_path = out_dir / f"{stem}_cell{int(cell_index)+1}_sigma_over_time.png"
		fig.savefig(out_path, dpi=200)
		print("saved:", out_path)
	plt.close(fig)


def deviation_analysis_between_cells(
	*,
	Y_trials: np.ndarray,
	press_mask: np.ndarray,
	t_sec: np.ndarray,
	out_dir: Path,
	stem: str,
) -> None:
	"""Plot 'sd of sd' across cells: std_over_cells( std_over_trials(y_cell(t)) )."""
	if Y_trials.ndim != 3 or int(Y_trials.shape[1]) < 2:
		return

	base_idx = np.where((t_sec >= float(BASELINE_TMIN_SEC)) & (t_sec < float(BASELINE_TMAX_SEC)))[0]

	# Per-cell sigma(t) across trials
	sig_all = np.std(Y_trials, axis=0, ddof=0)  # (n_cells, T)
	if int(np.sum(press_mask)) >= 2:
		sig_press = np.std(Y_trials[press_mask, :, :], axis=0, ddof=0)
	else:
		sig_press = np.full_like(sig_all, np.nan)
	if int(np.sum(~press_mask)) >= 2:
		sig_nopress = np.std(Y_trials[~press_mask, :, :], axis=0, ddof=0)
	else:
		sig_nopress = np.full_like(sig_all, np.nan)

	# Baseline pooled override
	if base_idx.size > 0:
		sig_press[:, base_idx] = sig_all[:, base_idx]
		sig_nopress[:, base_idx] = sig_all[:, base_idx]
	# If a condition lacks enough trials, fall back to pooled everywhere
	if not np.isfinite(sig_press).all():
		sig_press = sig_all
	if not np.isfinite(sig_nopress).all():
		sig_nopress = sig_all

	# sd of sd: std across cells of sigma(t)
	curve_press = np.std(sig_press, axis=0, ddof=0)
	curve_nopress = np.std(sig_nopress, axis=0, ddof=0)

	fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.2), constrained_layout=True)
	if base_idx.size > 0:
		ax.axvspan(float(t_sec[base_idx[0]]), float(t_sec[base_idx[-1]]), color="#dddddd", alpha=0.6, lw=0)
	ax.plot(t_sec, curve_press, color="#1b9e77", lw=1.8, label="press: sd_cells(σ(t))")
	ax.plot(t_sec, curve_nopress, color="#d95f02", lw=1.8, label="no-press: sd_cells(σ(t))")
	ax.axvline(float(BASELINE_TMAX_SEC), color="#111111", lw=0.8, alpha=0.6)
	ax.set_xlim(float(t_sec[0]), float(t_sec[-1]))
	ax.set_xlabel("time (s) from cue onset")
	ax.set_ylabel("sd across cells of σ(t)")
	ax.set_title("Between-cell variability of trial noise (sd of sd)")
	ax.spines["top"].set_visible(False)
	ax.spines["right"].set_visible(False)
	ax.legend(frameon=False)

	if SAVE_FIG:
		out_dir.mkdir(parents=True, exist_ok=True)
		out_path = out_dir / f"{stem}_between_cells_sd_of_sigma.png"
		fig.savefig(out_path, dpi=200)
		print("saved:", out_path)
	plt.close(fig)


def deviation_analysis_across_rats(
	*,
	df: pd.DataFrame,
	schema: CsvSchema,
	tp: TimeParams,
	tmin_sec: float | None,
	tmax_sec: float | None,
	out_dir: Path,
	stem: str,
) -> None:
	"""Across-rat variability of between-cell variability.

	For each rat in `df`, compute a curve:
	  c_rat(t) = std_over_cells( std_over_trials(y_cell(t)) )
	(with press/no-press split, baseline pooled).

	Then compute:
	  sd_over_rats(c_rat(t))
	"""
	rat_ids = sorted([int(x) for x in df["rat_id"].unique().tolist()])
	if not rat_ids:
		return

	# Use a common time axis for plotting
	T = int(schema.n_bins)
	t_full = tp.time_axis(T)
	_, tw, time_idx = slice_time_window(np.zeros((1, 1, T), dtype=float), t_full, tmin_sec=tmin_sec, tmax_sec=tmax_sec)
	if int(tw.size) < 2:
		return
	base_idx = np.where((tw >= float(BASELINE_TMIN_SEC)) & (tw < float(BASELINE_TMAX_SEC)))[0]

	curves_press: list[np.ndarray] = []
	curves_nopress: list[np.ndarray] = []
	kept_rats: list[int] = []

	for rid in rat_ids:
		Y, trial_nums, cell_ids = build_trial_range_tensor(
			df,
			rat_id=int(rid),
			trial_min=int(TRIAL_MIN),
			trial_max=int(TRIAL_MAX),
			schema=schema,
			require_complete_cells=True,
		)
		if Y.size == 0 or int(Y.shape[0]) < 2 or int(Y.shape[1]) < 1:
			continue
		# Slice time
		Yw = Y[:, :, time_idx]
		if Yw.size == 0 or int(Yw.shape[-1]) != int(tw.size):
			continue
		# Optional smoothing before any analysis
		if bool(SMOOTH):
			sigma_bins = float(GAUSS_SIGMA_MS) / float(tp.bin_ms)
			Yw = _smooth_gaussian_last_axis(Yw, sigma_bins=sigma_bins)

		# Behavior mask for this rat's kept trials
		beh_use = df[(df["rat_id"] == int(rid)) & (df["trial_num"] >= int(TRIAL_MIN)) & (df["trial_num"] <= int(TRIAL_MAX))]
		beh_by_trial = beh_use.groupby("trial_num")["behavior"].max().to_dict()
		pmask = np.array([int(beh_by_trial.get(int(tn), 0)) > 0 for tn in trial_nums], dtype=bool)

		# Per-cell sigma(t)
		sig_all = np.std(Yw, axis=0, ddof=0)  # (n_cells, T)
		if int(np.sum(pmask)) >= 2:
			sig_press = np.std(Yw[pmask, :, :], axis=0, ddof=0)
		else:
			sig_press = np.full_like(sig_all, np.nan)
		if int(np.sum(~pmask)) >= 2:
			sig_nopress = np.std(Yw[~pmask, :, :], axis=0, ddof=0)
		else:
			sig_nopress = np.full_like(sig_all, np.nan)

		# Baseline pooled override
		if base_idx.size > 0:
			sig_press[:, base_idx] = sig_all[:, base_idx]
			sig_nopress[:, base_idx] = sig_all[:, base_idx]
		if not np.isfinite(sig_press).all():
			sig_press = sig_all
		if not np.isfinite(sig_nopress).all():
			sig_nopress = sig_all

		# Between-cell variability curve for this rat
		curve_press = np.std(sig_press, axis=0, ddof=0)
		curve_nopress = np.std(sig_nopress, axis=0, ddof=0)
		curves_press.append(curve_press.astype(float))
		curves_nopress.append(curve_nopress.astype(float))
		kept_rats.append(int(rid))

	if len(kept_rats) < 2:
		return

	Cpress = np.stack(curves_press, axis=0)  # (n_rats, T)
	Cnopress = np.stack(curves_nopress, axis=0)
	curve_press_sd = np.std(Cpress, axis=0, ddof=0)
	curve_nopress_sd = np.std(Cnopress, axis=0, ddof=0)

	fig, ax = plt.subplots(1, 1, figsize=(7.5, 4.2), constrained_layout=True)
	if base_idx.size > 0:
		ax.axvspan(float(tw[base_idx[0]]), float(tw[base_idx[-1]]), color="#dddddd", alpha=0.6, lw=0)
	ax.plot(tw, curve_press_sd, color="#1b9e77", lw=1.8, label="press: sd_rats(sd_cells(σ(t)))")
	ax.plot(tw, curve_nopress_sd, color="#d95f02", lw=1.8, label="no-press: sd_rats(sd_cells(σ(t)))")
	ax.axvline(float(BASELINE_TMAX_SEC), color="#111111", lw=0.8, alpha=0.6)
	ax.set_xlim(float(tw[0]), float(tw[-1]))
	ax.set_xlabel("time (s) from cue onset")
	ax.set_ylabel("sd across rats")
	ax.set_title("Across-rat variability (sd of sd of σ)")
	ax.spines["top"].set_visible(False)
	ax.spines["right"].set_visible(False)
	ax.legend(frameon=False)

	if SAVE_FIG:
		out_dir.mkdir(parents=True, exist_ok=True)
		out_path = out_dir / f"{stem}_across_rats_sd_of_between_cells.png"
		fig.savefig(out_path, dpi=200)
		print("saved:", out_path)
	plt.close(fig)


# -------------------- Main --------------------


def main() -> None:
	import sys

	args = [Path(p) for p in sys.argv[1:]]
	if len(args) != 1:
		print("usage: python deviationAnalysis.py <csv_file>")
		return

	schema = CsvSchema(n_bins=int(CSV_N_BINS))
	tp = TimeParams(bin_ms=float(BIN_MS), time_start_sec=float(TIME_START_SEC))

	df = read_neuro_csv(args[0], schema)
	df = filter_by_trial_type(df, DS_TRIAL_TYPE)
	df = assign_cell_ids(df)

	cell_pairs = df[["rat_id", "cell_id"]].drop_duplicates()
	rat_cell_counts = cell_pairs.groupby("rat_id", sort=True)["cell_id"].nunique().sort_index()
	rat_cell_counts_str = " | ".join([f"{int(r)}={int(k)}" for r, k in rat_cell_counts.items()])

	print(f"loaded: {args[0]}")
	print(f"rows: {len(df)} | rats: {df['rat_id'].nunique()} | cells: {int(len(cell_pairs))}")
	print(f"cells by rat: {rat_cell_counts_str}")
	print(f"binning: n_bins={schema.n_bins} | bin_ms={BIN_MS} | time_start_sec={TIME_START_SEC}")
	if bool(SMOOTH):
		print(f"smoothing: gaussian on | sigma_ms={float(GAUSS_SIGMA_MS):g}")
	else:
		print("smoothing: off")

	# Build tensor for deviation analysis (requires multiple trials)
	Y, trial_nums, cell_ids = build_trial_range_tensor(
		df,
		rat_id=int(RAT_ID),
		trial_min=int(TRIAL_MIN),
		trial_max=int(TRIAL_MAX),
		schema=schema,
		require_complete_cells=True,
	)
	if Y.size == 0 or int(Y.shape[0]) < 2 or int(Y.shape[1]) < 1:
		print("no data for requested (rat, trial range) after filtering")
		return

	# Select the requested cell
	cell_ids_arr = np.asarray(cell_ids, dtype=int)
	match = np.where(cell_ids_arr == int(CELL_ID))[0]
	if match.size != 1:
		print(f"requested CELL_ID={int(CELL_ID)} not found in kept cells")
		print(f"kept cell_ids: {cell_ids}")
		return
	cell_index = int(match[0])

	# behavior per kept trial
	beh_use = df[(df["rat_id"] == int(RAT_ID)) & (df["trial_num"] >= int(TRIAL_MIN)) & (df["trial_num"] <= int(TRIAL_MAX))]
	beh_by_trial = beh_use.groupby("trial_num")["behavior"].max().to_dict()
	press_mask = np.array([int(beh_by_trial.get(int(tn), 0)) > 0 for tn in trial_nums], dtype=bool)
	n_press = int(np.sum(press_mask))
	n_nopress = int(len(trial_nums) - n_press)
	beh_str = f"press={n_press} no_press={n_nopress}"
	if len(trial_nums) > 0:
		beh_str += f" ({100.0 * n_press / float(len(trial_nums)):.1f}% press)"

	T = int(Y.shape[-1])
	t_sec = tp.time_axis(T)
	Yw, tw, _ = slice_time_window(Y, t_sec, tmin_sec=TMIN_SEC, tmax_sec=TMAX_SEC)
	if bool(SMOOTH):
		sigma_bins = float(GAUSS_SIGMA_MS) / float(tp.bin_ms)
		Yw = _smooth_gaussian_last_axis(Yw, sigma_bins=sigma_bins)

	print(f"mode: trial_range | rat={RAT_ID} trials={TRIAL_MIN}..{TRIAL_MAX} | trial_type={DS_TRIAL_TYPE} | behavior: {beh_str}")
	print(f"tensor Y: shape={tuple(Y.shape)} (ntrial, ncell, T)")
	print(f"windowed: shape={tuple(Yw.shape)} | span {tw[0]:.3f} .. {tw[-1]:.3f}")
	print(f"kept trials: {len(trial_nums)} | kept cells: {len(cell_ids)}")
	print(f"selected cell: CELL_ID={int(CELL_ID)} (cell_index={int(cell_index)+1} of {len(cell_ids)})")

	out_dir = args[0].parent / "deviation_analysis"
	stem = f"{args[0].stem}_rat{int(RAT_ID)}_trials{int(TRIAL_MIN)}-{int(TRIAL_MAX)}_{str(DS_TRIAL_TYPE).lower()}"
	deviation_analysis_single_cell(
		Y_trials=Yw,
		press_mask=press_mask,
		cell_index=cell_index,
		t_sec=tw,
		out_dir=out_dir,
		stem=stem,
	)
	deviation_analysis_between_cells(
		Y_trials=Yw,
		press_mask=press_mask,
		t_sec=tw,
		out_dir=out_dir,
		stem=stem,
	)
	deviation_analysis_across_rats(
		df=df,
		schema=schema,
		tp=tp,
		tmin_sec=TMIN_SEC,
		tmax_sec=TMAX_SEC,
		out_dir=out_dir,
		stem=stem,
	)


if __name__ == "__main__":
	main()

