"""guidedBgpfa-hpc.py — decoder-guided bGPFA

This module is a *single-program* entrypoint intended to:
1) Build the trial-range tensor with this project's semantics.
2) Fit bGPFA (mgplvm-pytorch) with chosen hyperparameters.
3) Run a simple linear decoder on inferred latents.

Checkpoint/export semantics
---------------------------
This script does NOT checkpoint by "best decoder score".

It exports exactly one checkpoint per run, chosen by the stop condition:
- Plateau stop: export the last model at plateau end
- Dip stop: export the model right before the dip starts (first decreasing eval)
- Otherwise: export the last eval at max_steps

Example: python magnolia-hpc/guidedBgpfa-hpc.py PFC_con_6.csv --rat-id 1 --tmin 0.5 --tmax 3.5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Defaults (CLI overrides a small subset)
# ============================================================

# Used when no positional CSV args are provided (e.g. sbatch invocation).
# Resolved via _resolve_input_path (cwd first, then this script directory).
DEFAULT_CSV_PATHS: list[str] = ["PFC_con_6.csv"]

# Trial-range selection / semantics
DEFAULT_RAT_ID: int | None = 1
TRIAL_MIN: int = 51
TRIAL_MAX: int = 150
DS_TRIAL_TYPE: Literal["plus", "minus", "both"] = "plus"

# Optional time window (seconds; applied after tensor building)
DEFAULT_TMIN_SEC: float | None = -1
DEFAULT_TMAX_SEC: float | None = 3.5

# Output directory (relative to this script). All run artifacts are written here.
# HPC note: this script writes artifacts under `magnolia-hpc/runs/<run_id>/` by default.
DEFAULT_RUNS_DIRNAME: str = "runs"


# ============================================================
# CSV/time conventions (keep consistent across scripts)
# ============================================================

BIN_MS: int = 50
TIME_START_SEC: float = -1.0

# CSV schema (headerless rows):
# [rat_id, unit_id, trial_num, trial_type, behavior, bin_1, ..., bin_T]
CSV_N_META_COLS: int = 5


# ============================================================
# bGPFA hyperparameters
# ============================================================


@dataclass(frozen=True)
class BgpfaConfig:
	# These mirror the project defaults used in bgpfaRangeTrial.py
	d_fit: int = 5
	ell0_bins: float = 4.0
	rho: float = 2.0
	max_steps: int = 15000
	n_mc: int = 50
	lrate: float = 3e-3
	ard: bool = True
	learn_sigma: bool = False

	# Measurement noise settings
	sigma_within_behavior: bool = True
	sigma_scale: float = 1.0
	sigma_agg: Literal["rms", "mean"] = "rms"

	# Decoder-guided training (minimal early stop)
	# We evaluate the decoder every `steps_per_eval` training iterations.
	# Export/stopping rules:
	# - plateau: export the last model at plateau end
	# - dip: export the model right BEFORE the dip starts (first decreasing eval)
	steps_per_eval: int = 40
	# Plateau rule is based on consecutive *small improvements* between evals.
	plateau_rel: float = 0.01
	# Only consider plateau-based early stopping once scores are meaningfully above 0.
	plateau_min_score: float = 0.05
	patience_evals: int = 20
	decline_patience: int = 15


# ============================================================
# Decoder hyperparameters
# ============================================================


@dataclass(frozen=True)
class DecoderConfig:
	# Windowed decoding (variable window; BOTH edges can move)
	# We search windows (t0,t1) where:
	# - (t1 - t0) in [min_window_bins, max_window_bins]
	# - successive t0 are spaced by start_step_bins
	# - optionally subsample window lengths via len_step_bins
	min_window_bins: int = 3
	max_window_bins: int = 10
	start_step_bins: int = 1
	len_step_bins: int = 1

	# CV + shuffle baseline
	n_splits: int = 5
	# Inner CV (for selecting LDA regularization on each outer fold)
	n_splits_inner: int = 3
	n_shuffles: int = 50
	# Window decoding uses nested CV over this grid.
	reg_grid: tuple[float, ...] = (1e-6, 1e-4, 1e-2, 1.0, 10.0)
	seed: int = 0

	# Feature selection
	# "ard_top3" => use ARD order from bGPFA export (preferred)
	# "manual"   => use dims_manual
	dims_mode: Literal["ard_top3", "manual"] = "ard_top3"
	dims_manual: tuple[int, int, int] = (0, 1, 2)


@dataclass(frozen=True)
class TrialSelection:
	trial_min: int
	trial_max: int
	ds_trial_type: Literal["plus", "minus", "both"]
	tmin_sec: float | None
	tmax_sec: float | None


@dataclass(frozen=True)
class SubjectSpec:
	"""One subject/data-file specification."""
	csv_path: Path
	rat_id: int | None


@dataclass(frozen=True)
class GuidedRunConfig:
	selection: TrialSelection
	bgpfa: BgpfaConfig
	decoder: DecoderConfig
	subjects: list[SubjectSpec]
	runs_dir: str | None
	run_id: str | None


# ============================================================
# Results containers
# ============================================================


@dataclass(frozen=True)
class BgpfaFitResult:
	"""Fitted bGPFA outputs."""
	lat_mu: np.ndarray  # (n_trials, T, d_fit)
	order: np.ndarray  # (d_fit,)
	t_sec: np.ndarray  # (T,)
	trial_nums: np.ndarray  # (n_trials,)
	press_mask: np.ndarray  # (n_trials,)
	trial_type: np.ndarray | None
	condition: str | None
	rat_id: int | None
	cell_ids: np.ndarray | None
	sigma_cells: np.ndarray | None
	sigma_scale: float
	sigma_within_behavior: bool
	sigma_mode: str
	model_info: dict[str, object]


@dataclass(frozen=True)
class DecoderResult:
	"""Decoder outputs."""
	win_t0: np.ndarray
	win_t1: np.ndarray
	win_tc: np.ndarray
	win_len_bins: np.ndarray
	deltaA_win: np.ndarray
	chosen_window: tuple[float, float]
	chosen_window_len_bins: int
	chosen_dims: tuple[int, int, int]
	A_fixed: np.ndarray
	A_shuf_fixed: np.ndarray
	deltaA_fixed: np.ndarray
	dec_score: float


@dataclass(frozen=True)
class GuidedHistory:
	eval_idx: np.ndarray
	steps: np.ndarray
	dataset_passes: np.ndarray
	dec_score: np.ndarray
	chosen_t0: np.ndarray
	chosen_t1: np.ndarray
	chosen_len_bins: np.ndarray


# ============================================================
# Core pipeline functions
# ============================================================


def build_trial_range_tensor_for_subject(*, subject: SubjectSpec, selection: TrialSelection):
	"""Load a CSV and build Y_trials + labels according to project semantics.
	"""
	df, t_sec_full, n_bins = _read_neuro_csv(Path(subject.csv_path))

	# Determine rat_id to use (selected from inside the CSV).
	rat_ids = sorted({int(x) for x in df["rat_id"].unique().tolist()})
	rat_id = subject.rat_id
	if rat_id is None:
		if len(rat_ids) != 1:
			raise ValueError(
				"CSV contains multiple rat_id values; set --rat-id (or SubjectSpec.rat_id) to disambiguate: "
				+ str(rat_ids)
			)
		rat_id = int(rat_ids[0])
	df = df.loc[df["rat_id"].astype(int) == int(rat_id)].copy()
	if df.empty:
		raise ValueError(f"No rows for rat_id={int(rat_id)}")

	# DS trial type filter.
	ds_mode = str(selection.ds_trial_type).strip().lower()
	if ds_mode in {"plus", "ds+", "+", "1"}:
		df = df.loc[df["trial_type"].astype(int) == 1].copy()
	elif ds_mode in {"minus", "ds-", "-", "0"}:
		df = df.loc[df["trial_type"].astype(int) == 0].copy()
	elif ds_mode in {"both", "all", "either"}:
		pass
	else:
		raise ValueError(f"Unknown DS_TRIAL_TYPE={ds_mode!r}")
	if df.empty:
		raise ValueError("No trials after DS_TRIAL_TYPE filtering")

	# Assign cell ids by trial_num reset semantics.
	df = _assign_cell_ids_by_trial_resets(df)

	# Build trial tensor for the requested range.
	trial_min = int(selection.trial_min)
	trial_max = int(selection.trial_max)
	if trial_max < trial_min:
		raise ValueError("trial_max must be >= trial_min")

	# IMPORTANT: if we filter rows upstream (e.g. DS_TRIAL_TYPE == plus/minus),
	# not every integer trial_num in [trial_min, trial_max] will remain.
	# We therefore define the target trial set as the trials that are actually
	# present after filtering.
	use_trial_mask = (df["trial_num"].astype(int) >= int(trial_min)) & (df["trial_num"].astype(int) <= int(trial_max))
	trial_nums_list = sorted({int(x) for x in df.loc[use_trial_mask, "trial_num"].astype(int).unique().tolist()})
	if not trial_nums_list:
		raise ValueError("No trials present in requested trial range after filtering")
	trial_nums = np.asarray(trial_nums_list, dtype=int)

	bin_cols = [c for c in df.columns if c.startswith("bin_")]
	if int(len(bin_cols)) != int(n_bins):
		raise RuntimeError("Unexpected bin column parsing")

	cell_ids = sorted({int(x) for x in df["cell_id"].unique().tolist()})
	if not cell_ids:
		raise ValueError("No cells found")

	# Keep only cells that contain all trials in the requested (filtered) set.
	cells_ok: list[int] = []
	first_behavior: np.ndarray | None = None
	first_trial_type: np.ndarray | None = None
	behavior_raw: np.ndarray | None = None
	trial_type_raw: np.ndarray | None = None
	Y_cells: list[np.ndarray] = []

	for cid in cell_ids:
		g = df.loc[df["cell_id"].astype(int) == int(cid)].copy()
		g = g.sort_values("trial_num")
		g = g.set_index(g["trial_num"].astype(int), drop=False)
		if not np.all(np.isin(trial_nums, g.index.values.astype(int))):
			continue
		# (n_trials, T)
		Y_ct = g.loc[trial_nums, bin_cols].to_numpy(dtype=float)
		b = g.loc[trial_nums, "behavior"].to_numpy(dtype=int)
		tt = g.loc[trial_nums, "trial_type"].to_numpy(dtype=int)
		if first_behavior is None:
			first_behavior = b
			first_trial_type = tt
			behavior_raw = b.copy()
			trial_type_raw = tt.copy()
		else:
			# Behavior + trial_type should be trial-level labels; enforce consistency.
			if not np.array_equal(b, first_behavior):
				raise ValueError(
					"behavior labels differ across cells for the same trial_num range; "
					"cannot build consistent press_mask"
				)
			if not np.array_equal(tt, first_trial_type):
				raise ValueError(
					"trial_type labels differ across cells for the same trial_num range; "
					"cannot build consistent trial_type"
				)
		Y_cells.append(Y_ct)
		cells_ok.append(int(cid))

	if not cells_ok:
		raise ValueError(
			"No complete cells in requested trial range (after filtering). "
			f"target_trials={int(trial_nums.size)} within [{int(trial_min)},{int(trial_max)}]"
		)

	# Stack into (n_trials, n_cells, T)
	Y_trials = np.stack(Y_cells, axis=1).astype(float)
	press_mask = (np.asarray(behavior_raw, dtype=int).ravel() == 1)
	trial_type = np.asarray(trial_type_raw, dtype=int).ravel()
	behavior = np.asarray(behavior_raw, dtype=int).ravel()

	# Slice time window AFTER tensor building.
	Y_trials, t_sec = _slice_time_window(
		Y_trials,
		t_sec_full,
		tmin_sec=selection.tmin_sec,
		tmax_sec=selection.tmax_sec,
	)

	condition = None
	return (
		Y_trials,
		t_sec,
		trial_nums,
		press_mask,
		trial_type,
		behavior,
		condition,
		int(rat_id),
		np.asarray(cells_ok, dtype=int),
	)


def fit_bgpfa_guided(
	*,
	Y_trials: np.ndarray,
	t_sec: np.ndarray,
	trial_nums: np.ndarray,
	press_mask: np.ndarray,
	trial_type: np.ndarray | None,
	condition: str | None,
	rat_id: int | None,
	cell_ids: np.ndarray | None,
	cfg: BgpfaConfig,
	dec_cfg: DecoderConfig,
	enable_decoder_guidance: bool = True,
	decoder_skip_reason: str | None = None,
	log_path: Path | None = None,
	log_prefix: str | None = None,
	checkpoint_dir: Path | None = None,
	checkpoint_stem: str | None = None,
) -> BgpfaFitResult:
	"""Fit bGPFA and return latents + metadata.

	Implementation will likely reuse logic from bgpfaRangeTrial.py (sigma estimate,
	mgplvm initialization, ARD ordering, and posterior latent extraction).
	"""
	# This function performs decoder-guided training and returns the EXPORTED checkpoint.
	# We do not do a train/val split here (minimal); decoder feedback is computed on all trials.

	if Y_trials.ndim != 3:
		raise ValueError("Y_trials must be (n_trials, n_cells, T)")
	n_trials, n_cells, T = (int(Y_trials.shape[0]), int(Y_trials.shape[1]), int(Y_trials.shape[2]))
	if n_trials < 2:
		raise ValueError("Need at least 2 trials")
	if int(t_sec.size) != int(T):
		raise ValueError("t_sec must match Y_trials time dimension")

	# mgplvm BFA can error if latent dimension exceeds available cells (ARD dim_scale vs x mismatch).
	# Keep requested d_fit as an upper bound, but clamp to n_cells for safety.
	d_fit_req = int(cfg.d_fit)
	d_fit_eff = int(max(1, min(int(d_fit_req), int(n_cells))))
	if d_fit_eff != d_fit_req:
		print(f"note: clamping d_fit {d_fit_req} -> {d_fit_eff} (n_cells={n_cells})")

	# Estimate measurement noise sigma (per cell).
	sigma_cells, sigma_t, sigma_mode = _estimate_sigma_from_trials(
		Y_trials,
		press_mask=press_mask,
		sigma_within_behavior=bool(cfg.sigma_within_behavior),
		sigma_agg=str(cfg.sigma_agg),
	)
	sigma_cells = np.maximum(np.asarray(sigma_cells, dtype=float) * float(cfg.sigma_scale), 1e-3)

	# Initialize mgplvm model.
	imp = _bgpfa_import()
	if imp is None:
		raise ImportError("mgplvm-pytorch and torch are required for bGPFA")
	torch, mgp = imp
	device = mgp.utils.get_device()
	data = torch.tensor(np.asarray(Y_trials, dtype=float), dtype=torch.get_default_dtype()).to(device)
	fit_ts = torch.tensor(np.arange(T), dtype=torch.get_default_dtype())[None, None, :].to(device)

	lik = mgp.likelihoods.Gaussian(
		n_cells,
		sigma=torch.tensor(sigma_cells, dtype=torch.get_default_dtype()),
		learn_sigma=bool(cfg.learn_sigma),
	)
	manif = mgp.manifolds.Euclid(T, int(d_fit_eff))
	var_dist = mgp.rdist.GP_circ(manif, T, n_trials, fit_ts, _scale=1, ell=float(cfg.ell0_bins))
	lprior = mgp.lpriors.Null(manif)

	mod = mgp.models.Lvgplvm(
		n_cells,
		T,
		int(d_fit_eff),
		n_trials,
		var_dist,
		lprior,
		lik,
		Y=Y_trials,
		learn_scale=False,
		ard=bool(cfg.ard),
		rel_scale=float(cfg.rho),
	).to(device)

	# Guided training: IMPORTANT mgplvm detail
	# mgplvm.crossval.train_model delegates to mgplvm.optimisers.svgp.fit, which
	# instantiates a NEW torch optimizer each call. Therefore calling train_model
	# repeatedly in chunks resets optimizer state (Adam momentum / LR schedule).
	# To keep behavior comparable to bgpfaRangeTrial.py, we call train_model ONCE
	# and perform periodic decoder eval via the callback.
	steps_per_eval = int(max(1, cfg.steps_per_eval))
	max_steps = int(max(1, cfg.max_steps))

	# Logging config.
	log_path = Path(log_path) if log_path is not None else None
	log_prefix = str(log_prefix) if log_prefix is not None else ""

	def _log_line(msg: str) -> None:
		if log_path is None:
			return
		log_path.parent.mkdir(parents=True, exist_ok=True)
		with open(log_path, "a", encoding="utf-8") as f:
			f.write(msg.rstrip("\n") + "\n")

	checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None
	checkpoint_stem = str(checkpoint_stem).strip() if checkpoint_stem is not None else ""
	ckpt_export_path: Path | None = None
	if checkpoint_dir is not None and checkpoint_stem:
		checkpoint_dir.mkdir(parents=True, exist_ok=True)
		ckpt_export_path = checkpoint_dir / f"{checkpoint_stem}_ckpt_export.pt"

	plateau_streak = 0
	decline_streak = 0
	prev_eval_score: float | None = None
	prev_eval_steps: int | None = None
	prev_eval_state: dict[str, object] | None = None

	last_eval_score: float | None = None
	last_eval_steps: int | None = None
	last_eval_state: dict[str, object] | None = None

	pre_dip_score: float | None = None
	pre_dip_steps: int | None = None
	pre_dip_state: dict[str, object] | None = None

	export_score: float | None = None
	export_steps: int | None = None
	export_state: dict[str, object] | None = None
	export_reason: str | None = None

	steps_hist: list[int] = []
	eval_idx_hist: list[int] = []
	passes_hist: list[float] = []
	score_hist: list[float] = []
	chosen_t0_hist: list[float] = []
	chosen_t1_hist: list[float] = []
	chosen_len_hist: list[int] = []

	# Use a cheaper decoder during training guidance to keep runtime reasonable.
	# Final decode (after export checkpoint) uses the full dec_cfg.
	guidance_dec_cfg = DecoderConfig(
		min_window_bins=int(dec_cfg.min_window_bins),
		max_window_bins=int(dec_cfg.max_window_bins),
		start_step_bins=int(dec_cfg.start_step_bins),
		len_step_bins=int(dec_cfg.len_step_bins),
		n_splits=int(min(3, int(dec_cfg.n_splits))),
		n_splits_inner=int(min(3, int(dec_cfg.n_splits_inner))),
		n_shuffles=int(min(10, int(dec_cfg.n_shuffles))),
		reg_grid=tuple(float(x) for x in dec_cfg.reg_grid),
		seed=int(dec_cfg.seed),
		dims_mode=dec_cfg.dims_mode,
		dims_manual=dec_cfg.dims_manual,
	)

	def _state_dict_cpu() -> dict[str, object]:
		return {k: v.detach().cpu().clone() for (k, v) in mod.state_dict().items()}

	def _save_export_ckpt(path: Path | None, *, reason: str, steps: int, score: float | None, state: dict[str, object]) -> None:
		if path is None:
			return
		payload = {
			"reason": str(reason),
			"steps": int(steps),
			"score": (float(score) if score is not None and np.isfinite(score) else None),
			"state_dict": state,
			"init": {
				"n_cells": int(n_cells),
				"T": int(T),
				"d_fit": int(d_fit_eff),
				"d_fit_requested": int(d_fit_req),
				"n_trials": int(n_trials),
				"ell0_bins": float(cfg.ell0_bins),
				"rho": float(cfg.rho),
				"ard": bool(cfg.ard),
				"learn_sigma": bool(cfg.learn_sigma),
			},
			"sigma_cells": np.asarray(sigma_cells, dtype=float),
			"cfg": asdict(cfg),
		}
		path.parent.mkdir(parents=True, exist_ok=True)
		torch.save(payload, path)

	def _stop_cb(mod_cb, i: int, loss_val) -> bool:
		# When guidance is disabled, do not stop early.
		if not bool(enable_decoder_guidance):
			return False
		nonlocal plateau_streak, decline_streak
		nonlocal prev_eval_score, prev_eval_steps, prev_eval_state
		nonlocal last_eval_score, last_eval_steps, last_eval_state
		nonlocal pre_dip_score, pre_dip_steps, pre_dip_state
		nonlocal export_score, export_steps, export_state, export_reason
		step = int(i) + 1
		# Only evaluate decoder at the configured cadence OR on the final step.
		if (step % int(steps_per_eval) != 0) and (step != int(max_steps)):
			return False

		# Extract latents + ARD order.
		lat_mu = mod.lat_dist.lat_mu.detach().cpu().numpy().astype(float)  # (n_trials,T,d)
		dim_scales = mod.obs.dim_scale.detach().cpu().numpy().flatten().astype(float)
		order = np.argsort(-dim_scales)
		dims = _choose_decoder_dims(order=order, cfg=dec_cfg, d_fit=int(d_fit_eff))

		# Full window enumeration every eval (controlled only by steps_per_eval).
		dec_tmp = _decode_press_from_latents(
			lat_mu=lat_mu,
			t_sec=np.asarray(t_sec, dtype=float),
			y=np.asarray(press_mask, dtype=int),
			dims=dims,
			cfg=guidance_dec_cfg,
			compute_fixed_plane=False,
		)
		score = float(dec_tmp.dec_score)
		chosen_t0 = float(dec_tmp.chosen_window[0])
		chosen_t1 = float(dec_tmp.chosen_window[1])
		chosen_len = int(dec_tmp.chosen_window_len_bins)

		state_now = _state_dict_cpu()
		last_eval_state = dict(state_now)
		last_eval_steps = int(step)
		last_eval_score = float(score)

		# Update history.
		eval_idx = int(len(eval_idx_hist) + 1)
		eval_idx_hist.append(int(eval_idx))
		steps_hist.append(int(step))
		passes_hist.append(float(step))
		score_hist.append(float(score))
		chosen_t0_hist.append(float(chosen_t0))
		chosen_t1_hist.append(float(chosen_t1))
		chosen_len_hist.append(int(chosen_len))

		# Plateau + dip logic uses successive eval-to-eval changes.
		if prev_eval_score is not None and prev_eval_steps is not None and prev_eval_state is not None:
			# Dip tracking.
			if float(score) < float(prev_eval_score):
				decline_streak = int(decline_streak + 1)
				plateau_streak = 0
				if int(decline_streak) == 1:
					pre_dip_state = dict(prev_eval_state)
					pre_dip_steps = int(prev_eval_steps)
					pre_dip_score = float(prev_eval_score)
			else:
				decline_streak = 0
				pre_dip_state = None
				pre_dip_steps = None
				pre_dip_score = None

			# Plateau tracking (non-decreasing, small improvement).
			if (
				float(score) >= float(prev_eval_score)
				and float(score) >= float(cfg.plateau_min_score)
				and float(prev_eval_score) >= float(cfg.plateau_min_score)
			):
				den = float(max(1e-6, abs(float(prev_eval_score))))
				rel_improve = float(score - prev_eval_score) / den
				if float(rel_improve) < float(cfg.plateau_rel):
					plateau_streak = int(plateau_streak + 1)
				else:
					plateau_streak = 0
			else:
				plateau_streak = 0

		# Log AFTER updating plateau/decline so columns reflect current state.
		_log_line(
			"\t".join(
				[
					str(log_prefix),
					str(int(eval_idx)),
					str(int(step)),
					f"{float(score):.6g}",
					str(int(plateau_streak)),
					str(int(decline_streak)),
					f"({float(chosen_t0):.3f},{float(chosen_t1):.3f})",
					str(int(chosen_len)),
					f"{int(dims[0])},{int(dims[1])},{int(dims[2])}",
				]
			)
		)

		# Update previous eval snapshot for next comparison.
		prev_eval_score = float(score)
		prev_eval_steps = int(step)
		prev_eval_state = dict(last_eval_state)

		# Stopping rules.
		if int(plateau_streak) >= int(cfg.patience_evals):
			export_state = dict(last_eval_state)
			export_steps = int(step)
			export_score = float(score)
			export_reason = "plateau_end"
			return True
		if int(decline_streak) >= int(cfg.decline_patience):
			if pre_dip_state is not None and pre_dip_steps is not None:
				export_state = dict(pre_dip_state)
				export_steps = int(pre_dip_steps)
				export_score = float(pre_dip_score) if pre_dip_score is not None else None
				export_reason = "pre_dip"
			else:
				export_state = dict(last_eval_state)
				export_steps = int(step)
				export_score = float(score)
				export_reason = "dip_fallback_last"
			return True

		return False

	train_ps = mgp.crossval.training_params(
		max_steps=int(max_steps),
		n_mc=int(cfg.n_mc),
		lrate=float(cfg.lrate),
		callback=(_stop_cb if bool(enable_decoder_guidance) else None),
		print_every=np.nan,
	)
	_ = mgp.crossval.train_model(mod, data, train_ps)

	# If nothing explicitly exported (e.g. no plateau/dip stop), export the last eval state.
	if export_state is None:
		if last_eval_state is not None and last_eval_steps is not None:
			export_state = dict(last_eval_state)
			export_steps = int(last_eval_steps)
			export_score = float(last_eval_score) if last_eval_score is not None else None
			export_reason = "max_steps_last" if int(last_eval_steps) >= int(max_steps) else "last_eval"
		else:
			export_state = _state_dict_cpu()
			export_steps = int(max_steps)
			export_score = None
			export_reason = "max_steps_no_decoder" if not bool(enable_decoder_guidance) else "fallback_current"
		# export_state set; will be saved once after training

	# Restore exported checkpoint and extract latents.
	if export_state is None or export_steps is None:
		raise RuntimeError("Internal error: export_state/export_steps not set")
	_save_export_ckpt(
		ckpt_export_path,
		reason=str(export_reason),
		steps=int(export_steps),
		score=export_score,
		state=export_state,
	)
	mod.load_state_dict(export_state)
	lat_mu_best = mod.lat_dist.lat_mu.detach().cpu().numpy().astype(float)
	dim_scales = mod.obs.dim_scale.detach().cpu().numpy().flatten().astype(float)
	order_best = np.argsort(-dim_scales)

	model_info: dict[str, object] = {
		"d_fit": int(d_fit_eff),
		"d_fit_requested": int(d_fit_req),
		"ell0_bins": float(cfg.ell0_bins),
		"rho": float(cfg.rho),
		"ard": bool(cfg.ard),
		"learn_sigma": bool(cfg.learn_sigma),
		"sigma_scale": float(cfg.sigma_scale),
		"steps_total": int(last_eval_steps) if last_eval_steps is not None else int(max_steps),
		"guided_steps_per_eval": int(steps_per_eval),
		"guided_plateau_rel": float(cfg.plateau_rel),
		"guided_plateau_min_score": float(cfg.plateau_min_score),
		"guided_export_reason": str(export_reason) if export_reason is not None else None,
		"guided_export_steps": int(export_steps) if export_steps is not None else None,
		"guided_export_score": float(export_score) if export_score is not None else None,
		"decoder_guidance_enabled": bool(enable_decoder_guidance),
		"decoder_skip_reason": (str(decoder_skip_reason) if decoder_skip_reason is not None else None),
		"checkpoint_export_path": str(ckpt_export_path) if ckpt_export_path is not None else None,
		"dim_scales": dim_scales.astype(float),
	}

	# Save history into model_info for export.
	model_info["guided_history_eval_idx"] = np.asarray(eval_idx_hist, dtype=int)
	model_info["guided_history_steps"] = np.asarray(steps_hist, dtype=int)
	model_info["guided_history_dataset_passes"] = np.asarray(passes_hist, dtype=float)
	model_info["guided_history_dec_score"] = np.asarray(score_hist, dtype=float)
	model_info["guided_history_chosen_t0"] = np.asarray(chosen_t0_hist, dtype=float)
	model_info["guided_history_chosen_t1"] = np.asarray(chosen_t1_hist, dtype=float)
	model_info["guided_history_chosen_len_bins"] = np.asarray(chosen_len_hist, dtype=int)

	return BgpfaFitResult(
		lat_mu=lat_mu_best,
		order=np.asarray(order_best, dtype=int),
		t_sec=np.asarray(t_sec, dtype=float),
		trial_nums=np.asarray(trial_nums, dtype=int),
		press_mask=np.asarray(press_mask, dtype=bool),
		trial_type=np.asarray(trial_type, dtype=int) if trial_type is not None else None,
		condition=condition,
		rat_id=int(rat_id) if rat_id is not None else None,
		cell_ids=np.asarray(cell_ids, dtype=int) if cell_ids is not None else None,
		sigma_cells=np.asarray(sigma_cells, dtype=float),
		sigma_scale=float(cfg.sigma_scale),
		sigma_within_behavior=bool(cfg.sigma_within_behavior),
		sigma_mode=str(sigma_mode),
		model_info=model_info,
	)



def decode_from_latents_guided(*, fit: BgpfaFitResult, cfg: DecoderConfig) -> DecoderResult:
	"""Decode press vs non-press from inferred latents."""
	lat_mu = np.asarray(fit.lat_mu, dtype=float)
	t_sec = np.asarray(fit.t_sec, dtype=float)
	y = np.asarray(fit.press_mask, dtype=int)

	dims = _choose_decoder_dims(order=np.asarray(fit.order, dtype=int), cfg=cfg, d_fit=int(lat_mu.shape[-1]))
	return _decode_press_from_latents(lat_mu=lat_mu, t_sec=t_sec, y=y, dims=dims, cfg=cfg)


def export_guided_outputs(*, out_dir: Path, subject: SubjectSpec, cfg: GuidedRunConfig, fit: BgpfaFitResult, dec: DecoderResult | None) -> None:
	"""Export NPZ + plots for one run."""
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)
	stem = Path(subject.csv_path).stem
	rat_id = fit.rat_id if fit.rat_id is not None else subject.rat_id
	rat_part = f"_rat{int(rat_id)}" if rat_id is not None else ""
	trial_part = f"_trials{int(cfg.selection.trial_min)}-{int(cfg.selection.trial_max)}_{cfg.selection.ds_trial_type}"
	out_stem = f"{stem}{rat_part}{trial_part}_guided_bgpfa"

	# 1) Export NPZ (schema aligned with masterDecoder expectations).
	npz_path = out_dir / f"{out_stem}_latents.npz"
	payload: dict[str, object] = {
		"lat_mu": np.asarray(fit.lat_mu, dtype=float),
		"order": np.asarray(fit.order, dtype=int),
		"t_sec": np.asarray(fit.t_sec, dtype=float),
		"trial_nums": np.asarray(fit.trial_nums, dtype=int),
		"press_mask": np.asarray(fit.press_mask, dtype=bool),
		"trial_type": np.asarray(fit.trial_type, dtype=int) if fit.trial_type is not None else None,
		"condition": np.asarray(fit.condition) if fit.condition is not None else None,
		"rat_id": int(fit.rat_id) if fit.rat_id is not None else None,
		"cell_ids": np.asarray(fit.cell_ids, dtype=int) if fit.cell_ids is not None else None,
		"sigma_cells": np.asarray(fit.sigma_cells, dtype=float) if fit.sigma_cells is not None else None,
		"sigma_scale": float(fit.sigma_scale),
		"sigma_within_behavior": bool(fit.sigma_within_behavior),
		"sigma_mode": str(fit.sigma_mode),
	}
	for k, v in (fit.model_info or {}).items():
		payload[f"model_{k}"] = v
	# Drop None keys for np.savez compatibility.
	payload = {k: v for (k, v) in payload.items() if v is not None}
	np.savez_compressed(npz_path, **payload)
	print("saved:", npz_path)

	# 2) Plots.
	plot_dir = out_dir
	_plot_training_progress(
		hist=_history_from_model_info(fit.model_info),
		out_path=plot_dir / f"{out_stem}_training_progress.png",
		export_steps=(int(fit.model_info.get("guided_export_steps")) if fit.model_info and fit.model_info.get("guided_export_steps") is not None else None),
		export_reason=(str(fit.model_info.get("guided_export_reason")) if fit.model_info and fit.model_info.get("guided_export_reason") is not None else None),
	)
	if dec is not None:
		_plot_window_decoder_curve(
			dec=dec,
			out_path=plot_dir / f"{out_stem}_decoder_window_search.png",
			title=f"Window search | dims={list(dec.chosen_dims)} | score={dec.dec_score:.4f}",
		)
		_plot_fixed_plane_curve(
			t_sec=np.asarray(fit.t_sec, dtype=float),
			dec=dec,
			out_path=plot_dir / f"{out_stem}_decoder_fixed_plane.png",
		)


# ============================================================
# Orchestration
# ============================================================


def _parse_optional_float(s: str) -> float | None:
	s2 = str(s).strip().lower()
	if s2 in {"none", "null"}:
		return None
	return float(s)


def _default_run_id() -> str:
	# Prefer Slurm job id for uniqueness on HPC.
	slurm_job_id = os.environ.get("SLURM_JOB_ID")
	if slurm_job_id:
		return str(slurm_job_id)
	# Local fallback.
	return time.strftime("%Y%m%d_%H%M%S")


def _ensure_dir(p: Path) -> Path:
	p = Path(p)
	p.mkdir(parents=True, exist_ok=True)
	return p


def _write_text(path: Path, text: str) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with open(path, "w", encoding="utf-8") as f:
		f.write(text)


def _write_run_metadata(*, run_dir: Path, run_id: str, cfg: GuidedRunConfig, argv: list[str]) -> None:
	def _jsonable(x: object) -> object:
		if isinstance(x, Path):
			return str(x)
		if isinstance(x, dict):
			return {str(k): _jsonable(v) for k, v in x.items()}
		if isinstance(x, (list, tuple)):
			return [_jsonable(v) for v in x]
		return x

	meta: dict[str, object] = {
		"run_id": str(run_id),
		"timestamp_unix": float(time.time()),
		"hostname": socket.gethostname(),
		"python": sys.version,
		"argv": list(argv),
		"config": _jsonable(asdict(cfg)),
		"env": {
			"SLURM_JOB_ID": os.environ.get("SLURM_JOB_ID"),
			"SLURM_JOB_NAME": os.environ.get("SLURM_JOB_NAME"),
			"SLURM_NODELIST": os.environ.get("SLURM_NODELIST"),
			"SLURM_NTASKS": os.environ.get("SLURM_NTASKS"),
			"SLURM_CPUS_PER_TASK": os.environ.get("SLURM_CPUS_PER_TASK"),
			"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
			"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
		},
	}
	_write_text(run_dir / "run_metadata.json", json.dumps(meta, indent=2, sort_keys=True))

	# Best-effort environment capture; do not fail runs if pip is unavailable.
	try:
		cp = subprocess.run(
			[sys.executable, "-m", "pip", "freeze"],
			check=False,
			capture_output=True,
			text=True,
		)
		_write_text(run_dir / "pip_freeze.txt", (cp.stdout or "") + (cp.stderr or ""))
	except Exception:
		pass


def _resolve_input_path(p: str | Path, *, csv_root: Path | None) -> Path:
	"""Resolve paths portably.

	- Absolute paths are used as-is.
	- Relative paths are first interpreted relative to the current working directory.
	- If that doesn't exist, they are interpreted relative to this script's directory.
	"""
	pp = Path(p)
	if pp.is_absolute():
		return pp
	if pp.exists():
		return pp.resolve()
	if csv_root is not None:
		cand = (Path(csv_root) / pp)
		if cand.exists():
			return cand.resolve()
	base_dir = Path(__file__).resolve().parent
	return (base_dir / pp).resolve()


def _list_rat_ids_in_csv(csv_path: Path) -> list[int]:
	"""List unique rat ids from a headerless CSV (reads only column 0)."""
	csv_path = Path(csv_path)
	df0 = pd.read_csv(csv_path, header=None, usecols=[0], names=["rat_id"], low_memory=False)
	rats = sorted({int(x) for x in df0["rat_id"].astype(int).unique().tolist()})
	return [int(r) for r in rats]


def _decoder_cv_feasible(y: np.ndarray, cfg: DecoderConfig) -> tuple[bool, str | None]:
	"""Return whether nested CV decoding can run (outer + inner)."""
	y = np.asarray(y, dtype=int).ravel()
	try:
		folds = _stratified_kfold_indices(y, int(cfg.n_splits), np.random.default_rng(int(cfg.seed)))
	except Exception as e:
		return False, f"outer_cv: {type(e).__name__}: {e}"
	for tr, _te in folds:
		y_tr = np.asarray(y[tr], dtype=int)
		try:
			_ = _stratified_kfold_indices(y_tr, int(cfg.n_splits_inner), np.random.default_rng(int(cfg.seed) + 1))
		except Exception as e:
			return False, f"inner_cv: {type(e).__name__}: {e}"
	return True, None


def _build_config_from_cli(argv: list[str] | None = None) -> GuidedRunConfig:
	parser = argparse.ArgumentParser(description="Decoder-guided bGPFA")
	parser.add_argument("csv", nargs="*", help="Headerless neural CSV path(s)")
	parser.add_argument("--csv-root", default=None, help="Optional root for relative CSV paths")
	parser.add_argument("--runs-dir", default=None, help="Root directory for run outputs (default: magnolia-hpc/runs)")
	parser.add_argument("--run-id", default=None, help="Run identifier (default: $SLURM_JOB_ID or timestamp)")
	parser.add_argument("--rat-id", type=int, default=(int(DEFAULT_RAT_ID) if DEFAULT_RAT_ID is not None else None))
	parser.add_argument(
		"--rats-batch",
		default="single",
		choices=["single", "con", "str", "all"],
		help="If not 'single', run all rats from matching CSV(s) sequentially in one job (ignores --rat-id)",
	)
	parser.add_argument("--tmin", type=_parse_optional_float, default=DEFAULT_TMIN_SEC)
	parser.add_argument("--tmax", type=_parse_optional_float, default=DEFAULT_TMAX_SEC)
	parser.add_argument("--trial-min", type=int, default=int(TRIAL_MIN))
	parser.add_argument("--trial-max", type=int, default=int(TRIAL_MAX))
	parser.add_argument("--ds-trial-type", default=str(DS_TRIAL_TYPE), choices=["plus", "minus", "both"])
	parser.add_argument("--max-steps", type=int, default=int(BgpfaConfig().max_steps))
	parser.add_argument("--steps-per-eval", type=int, default=int(BgpfaConfig().steps_per_eval))
	args = parser.parse_args(argv)

	csv_root = Path(args.csv_root).expanduser().resolve() if args.csv_root else None

	# If no CSVs are provided, fall back to defaults defined at the top of this file.
	# Keep this list small to avoid accidental multi-run jobs.
	csv_args = list(args.csv) if args.csv else list(DEFAULT_CSV_PATHS)
	if not csv_args:
		raise ValueError("No CSV paths provided")

	rats_batch = str(args.rats_batch).strip().lower()
	subjects: list[SubjectSpec] = []
	for p in csv_args:
		pp = _resolve_input_path(p, csv_root=csv_root)
		if not pp.exists():
			raise FileNotFoundError(f"CSV not found: {pp}")
		name = str(pp.name).lower()
		if rats_batch == "con" and ("_con_" not in name and "control" not in name and "con" not in name):
			continue
		if rats_batch == "str" and ("_str_" not in name and "stress" not in name and "str" not in name):
			continue
		if rats_batch != "single":
			for rid in _list_rat_ids_in_csv(pp):
				subjects.append(SubjectSpec(csv_path=pp, rat_id=int(rid)))
		else:
			subjects.append(SubjectSpec(csv_path=pp, rat_id=(int(args.rat_id) if args.rat_id is not None else None)))
	if not subjects:
		raise ValueError(f"No subjects found (rats_batch={rats_batch!r})")

	selection = TrialSelection(
		trial_min=int(args.trial_min),
		trial_max=int(args.trial_max),
		ds_trial_type=str(args.ds_trial_type).lower(),
		tmin_sec=args.tmin,
		tmax_sec=args.tmax,
	)

	return GuidedRunConfig(
		selection=selection,
		bgpfa=BgpfaConfig(max_steps=int(args.max_steps), steps_per_eval=int(args.steps_per_eval)),
		decoder=DecoderConfig(),
		subjects=subjects,
		runs_dir=(str(args.runs_dir) if args.runs_dir is not None else None),
		run_id=(str(args.run_id) if args.run_id is not None else None),
	)


@dataclass(frozen=True)
class RunPaths:
	runs_dir: Path
	run_id: str
	run_dir: Path
	checkpoints_dir: Path
	logs_path: Path


def _resolve_run_paths(*, runs_dir_arg: str | None, run_id_arg: str | None) -> RunPaths:
	base_dir = Path(__file__).resolve().parent
	runs_dir = Path(runs_dir_arg).expanduser().resolve() if runs_dir_arg else (base_dir / DEFAULT_RUNS_DIRNAME)
	run_id = str(run_id_arg).strip() if run_id_arg else _default_run_id()
	if not run_id:
		run_id = _default_run_id()
	run_dir = _ensure_dir(Path(runs_dir) / run_id)
	checkpoints_dir = _ensure_dir(run_dir / "checkpoints")
	logs_path = run_dir / "guidedBgpfalogs.txt"
	return RunPaths(
		runs_dir=Path(runs_dir),
		run_id=str(run_id),
		run_dir=Path(run_dir),
		checkpoints_dir=Path(checkpoints_dir),
		logs_path=Path(logs_path),
	)


def run_guided_bgpfa(cfg: GuidedRunConfig) -> None:
	"""Run the full pipeline.
	"""
	# Output root: one directory per run (default: magnolia-hpc/runs/<run_id>/).
	run_paths = _resolve_run_paths(runs_dir_arg=cfg.runs_dir, run_id_arg=cfg.run_id)
	_write_run_metadata(run_dir=run_paths.run_dir, run_id=run_paths.run_id, cfg=cfg, argv=sys.argv)

	# Single consolidated log file per run.
	logs_path = run_paths.logs_path
	if not logs_path.exists():
		with open(logs_path, "w", encoding="utf-8") as f:
			f.write("guidedBgpfa logs (append-only)\n")
			f.write("run\teval\tsteps\tscore\tplateau\tdecline\twin\tlen_bins\tdims\n")
	for subj in cfg.subjects:
		rat_id_msg = subj.rat_id
		print(f"guidedBgpfa | csv={subj.csv_path} | rat_id={rat_id_msg}")
		print(
			f"trial range: {cfg.selection.trial_min}-{cfg.selection.trial_max} | "
			f"DS_TRIAL_TYPE={cfg.selection.ds_trial_type} | "
			f"t={cfg.selection.tmin_sec}..{cfg.selection.tmax_sec}"
		)

		# 1) Build tensor
		(
			Y_trials,
			t_sec,
			trial_nums,
			press_mask,
			trial_type,
			behavior,
			condition,
			rat_id,
			cell_ids,
		) = build_trial_range_tensor_for_subject(subject=subj, selection=cfg.selection)

		# Run id (prefix) used in the consolidated log.
		stem = Path(subj.csv_path).stem
		rat_part = f"_rat{int(rat_id)}" if rat_id is not None else ""
		trial_part = f"_trials{int(cfg.selection.trial_min)}-{int(cfg.selection.trial_max)}_{cfg.selection.ds_trial_type}"
		out_stem = f"{stem}{rat_part}{trial_part}_guided_bgpfa"
		n_press = int(np.sum(np.asarray(press_mask, dtype=bool)))
		n_trials = int(np.asarray(press_mask).size)
		n_cells = int(Y_trials.shape[1])
		T = int(Y_trials.shape[2])
		print(f"tensor: n_trials={n_trials} n_cells={n_cells} T={T} press={n_press} nopress={int(n_trials - n_press)}")
		# Append a run-start marker + summary to consolidated log.
		with open(logs_path, "a", encoding="utf-8") as f:
			f.write(f"# RUN\t{out_stem}\n")
			f.write(f"# csv={subj.csv_path}\n")
			f.write(f"# rat_id={int(rat_id)}\n")
			f.write(f"# trials=[{int(cfg.selection.trial_min)},{int(cfg.selection.trial_max)}] ds={cfg.selection.ds_trial_type}\n")
			f.write(f"# time_window_sec={cfg.selection.tmin_sec}..{cfg.selection.tmax_sec} | bins={T} | t0={float(t_sec[0]):.3f} t1={float(t_sec[-1]):.3f}\n")
			f.write(f"# tensor: n_trials={n_trials} n_cells={n_cells} press={n_press} nopress={int(n_trials - n_press)}\n")
			f.write(
				"# bgpfa: "
				+ f"d_fit={cfg.bgpfa.d_fit} ell0_bins={cfg.bgpfa.ell0_bins} rho={cfg.bgpfa.rho} "
				+ f"max_steps={cfg.bgpfa.max_steps} steps_per_eval={cfg.bgpfa.steps_per_eval} "
				+ f"plateau_rel={cfg.bgpfa.plateau_rel} plateau_min_score={cfg.bgpfa.plateau_min_score} "
				+ f"patience_evals={cfg.bgpfa.patience_evals} decline_patience={cfg.bgpfa.decline_patience}\n"
			)
			f.write(
				"# decoder: "
				+ f"minL={cfg.decoder.min_window_bins} maxL={cfg.decoder.max_window_bins} "
				+ f"start_step={cfg.decoder.start_step_bins} len_step={cfg.decoder.len_step_bins} "
				+ f"n_splits={cfg.decoder.n_splits} n_shuffles={cfg.decoder.n_shuffles} reg_grid={list(cfg.decoder.reg_grid)}\n"
			)

		# 2) Fit bGPFA
		dec_ok, dec_reason = _decoder_cv_feasible(np.asarray(press_mask, dtype=int), cfg.decoder)
		enable_guidance = bool(dec_ok)
		if not enable_guidance:
			print(f"decoder skipped (sparse labels): {dec_reason}")
			with open(logs_path, "a", encoding="utf-8") as f:
				f.write(f"# decoder_skipped_reason={dec_reason}\n")

		fit = fit_bgpfa_guided(
			Y_trials=Y_trials,
			t_sec=t_sec,
			trial_nums=trial_nums,
			press_mask=press_mask,
			trial_type=trial_type,
			condition=condition,
			rat_id=rat_id,
			cell_ids=cell_ids,
			cfg=cfg.bgpfa,
			dec_cfg=cfg.decoder,
			enable_decoder_guidance=bool(enable_guidance),
			decoder_skip_reason=(str(dec_reason) if (not enable_guidance and dec_reason is not None) else None),
			log_path=logs_path,
			log_prefix=str(out_stem),
			checkpoint_dir=run_paths.checkpoints_dir,
			checkpoint_stem=str(out_stem),
		)

		# 3) Decode (optional)
		dec: DecoderResult | None
		if enable_guidance:
			dec = decode_from_latents_guided(fit=fit, cfg=cfg.decoder)
		else:
			dec = None

		# 4) Export
		export_guided_outputs(out_dir=run_paths.run_dir, subject=subj, cfg=cfg, fit=fit, dec=dec)


def main() -> None:
	cfg = _build_config_from_cli()
	run_guided_bgpfa(cfg)


# ============================================================
# Helpers (self-contained; DO NOT import bgpfaRangeTrial/masterDecoder)
# ============================================================


def _bgpfa_import():
	try:
		import torch  # type: ignore
		import mgplvm as mgp  # type: ignore

		# Performance defaults for modern NVIDIA GPUs (e.g., L40S).
		# TF32 typically accelerates matmul with minimal impact on downstream results.
		try:
			torch.backends.cuda.matmul.allow_tf32 = True
			torch.backends.cudnn.allow_tf32 = True
			if hasattr(torch, "set_float32_matmul_precision"):
				torch.set_float32_matmul_precision("high")
		except Exception:
			pass

		# Respect Slurm thread allocation if present.
		try:
			threads = os.environ.get("OMP_NUM_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK")
			if threads:
				n = int(threads)
				n = int(max(1, n))
				torch.set_num_threads(n)
				# Keep interop modest; helps avoid overhead for small ops.
				if hasattr(torch, "set_num_interop_threads"):
					torch.set_num_interop_threads(int(max(1, min(4, n))))
		except Exception:
			pass

		return torch, mgp
	except Exception:
		return None


def _read_neuro_csv(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray, int]:
	"""Read headerless neural CSV and return (df, t_sec, n_bins)."""
	csv_path = Path(csv_path)
	if not csv_path.exists():
		raise FileNotFoundError(str(csv_path))
	# Read once with no names to infer number of columns.
	df0 = pd.read_csv(csv_path, header=None, low_memory=False)
	if int(df0.shape[1]) <= int(CSV_N_META_COLS):
		raise ValueError("CSV has too few columns")
	n_bins = int(df0.shape[1]) - int(CSV_N_META_COLS)
	cols = ["rat_id", "unit_id", "trial_num", "trial_type", "behavior"] + [f"bin_{i+1}" for i in range(n_bins)]
	df0.columns = cols
	# Dtypes.
	for c in ["rat_id", "unit_id", "trial_num", "trial_type", "behavior"]:
		df0[c] = pd.to_numeric(df0[c], errors="raise").astype(int)
	bin_cols = [c for c in cols if c.startswith("bin_")]
	for c in bin_cols:
		df0[c] = pd.to_numeric(df0[c], errors="raise").astype(float)
	# Time axis.
	t_sec = TIME_START_SEC + (np.arange(n_bins, dtype=float) * (float(BIN_MS) / 1000.0))
	return df0, t_sec.astype(float), int(n_bins)


def _assign_cell_ids_by_trial_resets(df: pd.DataFrame) -> pd.DataFrame:
	"""Assign cell_id by trial_num decreasing resets; ignores unit_id."""
	df = df.sort_index().copy()
	trial_num = df["trial_num"].astype(int).to_numpy()
	# A new cell starts when trial_num decreases vs previous row.
	resets = np.zeros_like(trial_num, dtype=bool)
	resets[1:] = trial_num[1:] < trial_num[:-1]
	cell_id = np.cumsum(resets).astype(int)
	df["cell_id"] = cell_id
	return df


def _slice_time_window(
	Y_trials: np.ndarray,
	t_sec: np.ndarray,
	*,
	tmin_sec: float | None,
	tmax_sec: float | None,
) -> tuple[np.ndarray, np.ndarray]:
	Y_trials = np.asarray(Y_trials, dtype=float)
	t = np.asarray(t_sec, dtype=float).ravel()
	if Y_trials.ndim != 3:
		raise ValueError("Y_trials must be 3D")
	if int(t.size) != int(Y_trials.shape[2]):
		raise ValueError("t_sec must match time dimension")
	mask = np.ones((int(t.size),), dtype=bool)
	if tmin_sec is not None:
		mask &= t >= float(tmin_sec)
	if tmax_sec is not None:
		mask &= t <= float(tmax_sec)
	idx = np.flatnonzero(mask)
	if int(idx.size) < 2:
		raise ValueError("Time window too small")
	return Y_trials[:, :, idx], t[idx]


def _estimate_sigma_from_trials(
	Y_trials: np.ndarray,
	*,
	press_mask: np.ndarray | None,
	sigma_within_behavior: bool,
	sigma_agg: str,
) -> tuple[np.ndarray, np.ndarray, str]:
	"""Estimate per-cell sigma with optional within-behavior pooled variance."""
	Y = np.asarray(Y_trials, dtype=float)
	if Y.ndim != 3 or int(Y.shape[0]) < 2:
		raise ValueError("Y_trials must be (n_trials,n_cells,T) with n_trials>=2")
	# Std across all trials for each cell/time-bin.
	sigma_t_all = np.std(Y, axis=0, ddof=0)  # (n_cells, T)
	sigma_t = sigma_t_all
	sigma_mode = "all_trials"
	if sigma_within_behavior and press_mask is not None and int(press_mask.shape[0]) == int(Y.shape[0]):
		pm = np.asarray(press_mask, dtype=bool).ravel()
		n1 = int(np.sum(pm))
		n0 = int(np.sum(~pm))
		if n1 >= 2 and n0 >= 2:
			Y1 = Y[pm, :, :]
			Y0 = Y[~pm, :, :]
			v1 = np.var(Y1, axis=0, ddof=0)
			v0 = np.var(Y0, axis=0, ddof=0)
			vpool = (float(n1) * v1 + float(n0) * v0) / float(n1 + n0)
			sigma_t = np.sqrt(np.maximum(vpool, 0.0))
			sigma_mode = "within_behavior_pooled"
	# Aggregate across time.
	agg = str(sigma_agg).strip().lower()
	if agg == "mean":
		sigma_cells = np.mean(sigma_t, axis=1)
	else:
		sigma_cells = np.sqrt(np.mean(np.square(sigma_t), axis=1))
	return sigma_cells.astype(float), sigma_t.astype(float), str(sigma_mode)


def _stratified_kfold_indices(y: np.ndarray, n_splits: int, rng: np.random.Generator):
	y = np.asarray(y, dtype=int).ravel()
	if int(n_splits) < 2:
		raise ValueError("n_splits must be >=2")
	idx0 = np.flatnonzero(y == 0)
	idx1 = np.flatnonzero(y == 1)
	n0 = int(idx0.size)
	n1 = int(idx1.size)
	if n0 < 2 or n1 < 2:
		raise ValueError("Need >=2 samples per class")

	# Adaptive splits: never request more folds than the smallest class, and
	# ensure every train split has >=2 samples per class.
	k = int(min(int(n_splits), int(min(n0, n1))))
	if k < 2:
		raise ValueError("Not enough samples per class for stratified K-fold")
	while k >= 2:
		max_te0 = int(math.ceil(float(n0) / float(k)))
		max_te1 = int(math.ceil(float(n1) / float(k)))
		if (n0 - max_te0) >= 2 and (n1 - max_te1) >= 2:
			break
		k -= 1
	if k < 2:
		raise ValueError("Not enough samples per class for stratified K-fold with train>=2/class")
	rng.shuffle(idx0)
	rng.shuffle(idx1)
	folds0 = np.array_split(idx0, k)
	folds1 = np.array_split(idx1, k)
	folds = []
	for kk in range(k):
		te = np.concatenate([folds0[kk], folds1[kk]])
		tr_mask = np.ones_like(y, dtype=bool)
		tr_mask[te] = False
		tr = np.flatnonzero(tr_mask)
		folds.append((tr, te))
	return folds


def _fit_lda_binary(X: np.ndarray, y: np.ndarray, *, reg: float, prior: Literal["empirical", "equal"]) -> tuple[np.ndarray, float]:
	X = np.asarray(X, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	if X.ndim != 2:
		raise ValueError("X must be 2D")
	if int(X.shape[0]) != int(y.size):
		raise ValueError("X and y size mismatch")
	idx1 = (y == 1)
	idx0 = ~idx1
	if int(np.sum(idx1)) < 2 or int(np.sum(idx0)) < 2:
		raise ValueError("Need >=2 samples per class")
	mu1 = np.mean(X[idx1], axis=0)
	mu0 = np.mean(X[idx0], axis=0)
	Xc1 = X[idx1] - mu1
	Xc0 = X[idx0] - mu0
	# Pooled covariance.
	S = (Xc1.T @ Xc1 + Xc0.T @ Xc0) / float(X.shape[0])
	S = S + (float(reg) * np.eye(int(S.shape[0]), dtype=float))
	# Solve S w = (mu1 - mu0)
	w = np.linalg.solve(S, (mu1 - mu0).astype(float))
	if prior == "equal":
		log_prior = 0.0
	else:
		pi1 = float(np.mean(idx1))
		pi1 = float(np.clip(pi1, 1e-6, 1 - 1e-6))
		log_prior = float(np.log(pi1 / (1.0 - pi1)))
	b = float(-0.5 * (mu1 + mu0) @ w + log_prior)
	return w.astype(float), float(b)


def _predict_linear(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
	X = np.asarray(X, dtype=float)
	s = (X @ np.asarray(w, dtype=float).ravel()) + float(b)
	return (s >= 0.0).astype(int)


def _sanitize_reg_grid(grid: tuple[float, ...] | list[float] | np.ndarray) -> np.ndarray:
	arr = np.asarray(grid, dtype=float).ravel()
	arr = arr[np.isfinite(arr) & (arr > 0.0)]
	if int(arr.size) < 1:
		arr = np.asarray([1e-6], dtype=float)
	return arr


def _select_reg_by_cv(
	X: np.ndarray,
	y_sel: np.ndarray,
	*,
	reg_grid_sel: tuple[float, ...] | list[float] | np.ndarray,
	n_splits_sel: int,
	seed_sel: int,
	prior: Literal["empirical", "equal"],
) -> float:
	X = np.asarray(X, dtype=float)
	y_sel = np.asarray(y_sel, dtype=int).ravel()
	regs = _sanitize_reg_grid(reg_grid_sel)
	rng = np.random.default_rng(int(seed_sel))
	folds_sel = _stratified_kfold_indices(y_sel, int(n_splits_sel), rng)
	best_reg = float(regs[0])
	best_score = -1.0
	for rg in regs:
		acc = []
		for tr, te in folds_sel:
			w, b = _fit_lda_binary(X[tr], y_sel[tr], reg=float(rg), prior=prior)
			pred = _predict_linear(X[te], w, b)
			acc.append(float(np.mean(pred == y_sel[te])))
		sc = float(np.mean(acc)) if acc else float("nan")
		if np.isfinite(sc) and (sc > best_score + 1e-12):
			best_score = float(sc)
			best_reg = float(rg)
	return float(best_reg)


def _choose_decoder_dims(*, order: np.ndarray, cfg: DecoderConfig, d_fit: int) -> tuple[int, int, int]:
	if int(d_fit) < 3:
		raise ValueError("Need d_fit>=3 for 3D plane visualization")
	mode = str(cfg.dims_mode).lower()
	if mode == "manual":
		d = tuple(int(x) for x in cfg.dims_manual)
		if len(d) != 3:
			raise ValueError("dims_manual must have 3 entries")
		if any((x < 0 or x >= int(d_fit)) for x in d):
			raise ValueError("dims_manual out of range")
		return d  # type: ignore
	# ard_top3
	ord = np.asarray(order, dtype=int).ravel()
	if int(ord.size) < 3:
		return (0, 1, 2)
	d = tuple(int(x) for x in ord[:3].tolist())
	return d  # type: ignore


def _decode_press_window_search_variable(
	lat_mu: np.ndarray,
	*,
	y: np.ndarray,
	dims: tuple[int, int, int],
	t_sec: np.ndarray,
	min_window_bins: int,
	max_window_bins: int,
	start_step_bins: int,
	len_step_bins: int,
	n_splits: int,
	n_splits_inner: int,
	n_shuffles: int,
	reg_grid: tuple[float, ...] | list[float] | np.ndarray,
	seed: int,
	n_jobs: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	lat_mu = np.asarray(lat_mu, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	tt = np.asarray(t_sec, dtype=float).ravel()
	if lat_mu.ndim != 3:
		raise ValueError("lat_mu must be (n_trials,T,d)")
	n_trials, T, d_fit = (int(lat_mu.shape[0]), int(lat_mu.shape[1]), int(lat_mu.shape[2]))
	if int(y.size) != int(n_trials):
		raise ValueError("y must match n_trials")
	if int(tt.size) != int(T):
		tt = np.arange(T, dtype=float)

	minL = int(max(1, min_window_bins))
	maxL = int(max(minL, max_window_bins))
	maxL = int(min(maxL, T))
	start_step_bins = int(max(1, start_step_bins))
	len_step_bins = int(max(1, len_step_bins))

	# Enumerate windows (ordering must remain stable for tie-break rules downstream).
	windows_t0: list[int] = []
	windows_t1: list[int] = []
	for L in range(int(minL), int(maxL) + 1, int(len_step_bins)):
		for t0 in range(0, int(T) - int(L) + 1, int(start_step_bins)):
			windows_t0.append(int(t0))
			windows_t1.append(int(t0 + L))
	if not windows_t0:
		windows_t0 = [0]
		windows_t1 = [int(T)]

	t0s = np.asarray(windows_t0, dtype=int)
	t1s = np.asarray(windows_t1, dtype=int)
	Ls = (t1s - t0s).astype(int)
	W = int(t0s.size)

	# Fixed folds for this evaluation.
	rng_folds = np.random.default_rng(int(seed))
	folds = _stratified_kfold_indices(y, int(n_splits), rng_folds)
	reg_grid_arr = np.asarray(reg_grid, dtype=float).ravel()
	reg_grid_arr = reg_grid_arr[np.isfinite(reg_grid_arr) & (reg_grid_arr > 0.0)]
	if int(reg_grid_arr.size) < 1:
		reg_grid_arr = np.asarray([1e-6], dtype=float)
	n_splits_inner = int(max(2, int(n_splits_inner)))

	# Precompute inner folds per outer fold (stable across windows within this eval).
	inner_folds_by_outer: list[list[tuple[np.ndarray, np.ndarray]]] = []
	for k_fold, (tr, _te) in enumerate(folds):
		ytr = np.asarray(y[tr], dtype=int)
		rng_inner = np.random.default_rng(int(seed) + 7919 * int(k_fold) + 17)
		try:
			inner_folds_by_outer.append(_stratified_kfold_indices(ytr, int(n_splits_inner), rng_inner))
		except Exception:
			inner_folds_by_outer.append([])

	# Precompute window-mean features for all windows via cumulative sums.
	d = np.array([int(dims[0]), int(dims[1]), int(dims[2])], dtype=int)
	lat_d = np.asarray(lat_mu[:, :, d], dtype=float)  # (n_trials,T,3)
	cs = np.cumsum(lat_d, axis=1, dtype=float)
	cs = np.concatenate([np.zeros((int(n_trials), 1, 3), dtype=float), cs], axis=1)  # (n_trials,T+1,3)
	diff = cs[:, t1s, :] - cs[:, t0s, :]
	Xw_all = diff / np.maximum(Ls[None, :, None].astype(float), 1.0)

	A_win = np.zeros((W,), dtype=float)
	A_shuf = np.zeros((W,), dtype=float)

	def _score_one(i: int) -> tuple[int, float, float]:
		Xw = np.asarray(Xw_all[:, int(i), :], dtype=float)
		# Nested CV: choose reg on each outer fold via inner CV on training split.
		outer_regs: list[float] = []
		acc_outer: list[float] = []
		for k_fold, (tr, te) in enumerate(folds):
			Xtr = np.asarray(Xw[tr], dtype=float)
			ytr = np.asarray(y[tr], dtype=int)
			best_reg = float(reg_grid_arr[0])
			best_score = -1.0
			inner_folds = inner_folds_by_outer[int(k_fold)]
			if inner_folds:
				for rg in reg_grid_arr:
					acc_in = []
					for tr2, te2 in inner_folds:
						w2, b2 = _fit_lda_binary(Xtr[tr2], ytr[tr2], reg=float(rg), prior="empirical")
						pred2 = _predict_linear(Xtr[te2], w2, b2)
						acc_in.append(float(np.mean(pred2 == ytr[te2])))
					sc = float(np.mean(acc_in)) if acc_in else float("nan")
					if np.isfinite(sc) and (sc > best_score + 1e-12):
						best_score = float(sc)
						best_reg = float(rg)
			outer_regs.append(float(best_reg))
			w, b = _fit_lda_binary(Xw[tr], y[tr], reg=float(best_reg), prior="empirical")
			pred = _predict_linear(Xw[te], w, b)
			acc_outer.append(float(np.mean(pred == y[te])))
		A = float(np.mean(acc_outer)) if acc_outer else float("nan")

		# Shuffle baseline: shuffle training labels within each fold (keeps class counts per fold).
		rng_w = np.random.default_rng(int(seed) + 1000003 * int(i))
		acc_sh = []
		for _ in range(int(max(1, n_shuffles))):
			acc_k = []
			for k_fold, (tr, te) in enumerate(folds):
				ytr_sh = rng_w.permutation(y[tr])
				w, b = _fit_lda_binary(Xw[tr], ytr_sh, reg=float(outer_regs[k_fold]), prior="empirical")
				pred = _predict_linear(Xw[te], w, b)
				acc_k.append(float(np.mean(pred == y[te])))
			acc_sh.append(float(np.mean(acc_k)) if acc_k else float("nan"))
		A_sh = float(np.mean(acc_sh)) if acc_sh else float("nan")
		return int(i), float(A), float(A_sh)

	# Use all allocated cores by default (Slurm), but never more than W.
	if n_jobs is None:
		n_jobs = int(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
	try:
		n_jobs_i = int(n_jobs)
	except Exception:
		n_jobs_i = 1
	n_jobs_i = int(max(1, min(int(n_jobs_i), int(W))))

	if int(n_jobs_i) <= 1 or int(W) <= 1:
		for i in range(int(W)):
			_, A, A_sh = _score_one(int(i))
			A_win[int(i)] = float(A)
			A_shuf[int(i)] = float(A_sh)
	else:
		with ThreadPoolExecutor(max_workers=int(n_jobs_i)) as ex:
			for i, A, A_sh in ex.map(_score_one, range(int(W))):
				A_win[int(i)] = float(A)
				A_shuf[int(i)] = float(A_sh)

	win_t0 = tt[t0s].astype(float)
	win_t1 = tt[np.maximum(t1s - 1, 0)].astype(float)
	win_tc = tt[t0s + np.maximum((Ls - 1) // 2, 0)].astype(float)
	win_len = Ls.astype(int)

	deltaA = A_win - A_shuf
	return win_t0, win_t1, win_tc, win_len, A_win, A_shuf, deltaA


def _decode_press_from_latents(
	*,
	lat_mu: np.ndarray,
	t_sec: np.ndarray,
	y: np.ndarray,
	dims: tuple[int, int, int],
	cfg: DecoderConfig,
	compute_fixed_plane: bool = True,
) -> DecoderResult:
	win_t0, win_t1, win_tc, win_len, A_win, A_shuf, deltaA = _decode_press_window_search_variable(
		lat_mu,
		y=y,
		dims=dims,
		t_sec=t_sec,
		min_window_bins=int(cfg.min_window_bins),
		max_window_bins=int(cfg.max_window_bins),
		start_step_bins=int(cfg.start_step_bins),
		len_step_bins=int(cfg.len_step_bins),
		n_splits=int(cfg.n_splits),
		n_splits_inner=int(cfg.n_splits_inner),
		n_shuffles=int(cfg.n_shuffles),
		reg_grid=tuple(float(x) for x in cfg.reg_grid),
		seed=int(cfg.seed),
	)

	# Choose best window by deltaA; tie-break by shorter window then earlier.
	if int(deltaA.size) < 1:
		raise ValueError("No windows evaluated")
	best = int(np.nanargmax(deltaA))
	# tie-break
	best_val = float(deltaA[best])
	cands = np.flatnonzero(np.isfinite(deltaA) & (np.abs(deltaA - best_val) <= 1e-12))
	if int(cands.size) > 1:
		lens = win_len[cands]
		min_len = int(np.min(lens))
		c2 = cands[lens == min_len]
		if int(c2.size) > 1:
			# earliest start
			best = int(c2[int(np.argmin(win_t0[c2]))])
		else:
			best = int(c2[0])

	chosen_t0 = float(win_t0[best])
	chosen_t1 = float(win_t1[best])
	chosen_len = int(win_len[best])

	t = np.asarray(t_sec, dtype=float).ravel()
	T = int(t.size)
	A_fixed = np.zeros((0,), dtype=float)
	A_shuf_fixed = np.zeros((0,), dtype=float)
	deltaA_fixed = np.zeros((0,), dtype=float)
	if bool(compute_fixed_plane):
		# Fit visualization-friendly plane on chosen window with equal priors.
		# Re-enumerate windows to recover indices (same ordering).
		minL = int(max(1, int(cfg.min_window_bins)))
		maxL = int(max(minL, int(cfg.max_window_bins)))
		maxL = int(min(maxL, T))
		windows = []
		for L in range(int(minL), int(maxL) + 1, int(max(1, int(cfg.len_step_bins)))):
			for t0 in range(0, int(T) - int(L) + 1, int(max(1, int(cfg.start_step_bins)))):
				windows.append((int(t0), int(t0 + L)))
		best_t0, best_t1 = windows[int(best)] if windows else (0, int(T))
		d = np.array([int(dims[0]), int(dims[1]), int(dims[2])], dtype=int)
		Xw_best = np.mean(np.asarray(lat_mu[:, best_t0:best_t1, d], dtype=float), axis=1)
		reg_plane = _select_reg_by_cv(
			Xw_best,
			y,
			reg_grid_sel=tuple(float(x) for x in cfg.reg_grid),
			n_splits_sel=int(cfg.n_splits),
			seed_sel=int(cfg.seed) + 4242,
			prior="equal",
		)
		w, b = _fit_lda_binary(Xw_best, y, reg=float(reg_plane), prior="equal")

		# Score fixed plane across all time bins.
		A_fixed = np.zeros((T,), dtype=float)
		A_shuf_fixed = np.zeros((T,), dtype=float)
		rng = np.random.default_rng(int(cfg.seed))
		for ti in range(T):
			Xt = np.asarray(lat_mu[:, ti, d], dtype=float)
			pred = _predict_linear(Xt, w, b)
			A_fixed[ti] = float(np.mean(pred == y))
			acc_sh = []
			for _ in range(int(max(1, cfg.n_shuffles))):
				y_sh = rng.permutation(y)
				# Keep the plane fixed; shuffle labels to estimate chance baseline.
				acc_sh.append(float(np.mean(pred == y_sh)))
			A_shuf_fixed[ti] = float(np.mean(acc_sh))
		deltaA_fixed = A_fixed - A_shuf_fixed

	# Guidance scalar: chosen window deltaA (the window itself is chosen by max(deltaA)).
	dec_score = float(deltaA[best])

	return DecoderResult(
		win_t0=np.asarray(win_t0, dtype=float),
		win_t1=np.asarray(win_t1, dtype=float),
		win_tc=np.asarray(win_tc, dtype=float),
		win_len_bins=np.asarray(win_len, dtype=int),
		deltaA_win=np.asarray(deltaA, dtype=float),
		chosen_window=(chosen_t0, chosen_t1),
		chosen_window_len_bins=int(chosen_len),
		chosen_dims=(int(dims[0]), int(dims[1]), int(dims[2])),
		A_fixed=np.asarray(A_fixed, dtype=float),
		A_shuf_fixed=np.asarray(A_shuf_fixed, dtype=float),
		deltaA_fixed=np.asarray(deltaA_fixed, dtype=float),
		dec_score=float(dec_score),
	)
def _history_from_model_info(model_info: dict[str, object] | None) -> GuidedHistory:
	if not model_info:
		return GuidedHistory(
			eval_idx=np.zeros((0,), dtype=int),
			steps=np.zeros((0,), dtype=int),
			dataset_passes=np.zeros((0,), dtype=float),
			dec_score=np.zeros((0,), dtype=float),
			chosen_t0=np.zeros((0,), dtype=float),
			chosen_t1=np.zeros((0,), dtype=float),
			chosen_len_bins=np.zeros((0,), dtype=int),
		)
	return GuidedHistory(
		eval_idx=np.asarray(model_info.get("guided_history_eval_idx", []), dtype=int),
		steps=np.asarray(model_info.get("guided_history_steps", []), dtype=int),
		dataset_passes=np.asarray(model_info.get("guided_history_dataset_passes", []), dtype=float),
		dec_score=np.asarray(model_info.get("guided_history_dec_score", []), dtype=float),
		chosen_t0=np.asarray(model_info.get("guided_history_chosen_t0", []), dtype=float),
		chosen_t1=np.asarray(model_info.get("guided_history_chosen_t1", []), dtype=float),
		chosen_len_bins=np.asarray(model_info.get("guided_history_chosen_len_bins", []), dtype=int),
	)


def _plot_training_progress(*, hist: GuidedHistory, out_path: Path, export_steps: int | None, export_reason: str | None) -> None:
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
	if int(hist.dataset_passes.size) > 0:
		ax.plot(hist.dataset_passes, hist.dec_score, "-o", ms=4, lw=1.5, c="k")
		title = "Decoder-guided training progress"
		if export_steps is not None and int(hist.steps.size) > 0:
			xs = np.asarray(hist.steps, dtype=float)
			x0 = float(export_steps)
			if np.any(np.asarray(hist.steps, dtype=int) == int(export_steps)):
				idx = int(np.flatnonzero(np.asarray(hist.steps, dtype=int) == int(export_steps))[-1])
			else:
				idx = int(np.nanargmin(np.abs(xs - x0)))
			y0 = float(np.asarray(hist.dec_score, dtype=float)[idx])
			ax.scatter([x0], [y0], s=80, c="b", marker="s", zorder=6)
			ax.axvline(x0, c="b", lw=1.2, alpha=0.6)
			if export_reason:
				title = f"{title} (export: {export_reason})"
		ax.set_title(title)
		ax.set_xlabel("dataset_passes (full-batch steps)")
		ax.set_ylabel("decoder score (deltaA)")
	else:
		ax.set_title("Decoder-guided training progress (no history)")
		ax.set_axis_off()
	fig.savefig(out_path, dpi=220)
	plt.close(fig)
	print("saved:", out_path)


def _plot_window_decoder_curve(*, dec: DecoderResult, out_path: Path, title: str) -> None:
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
	# scatter; size encodes window length
	sz = 18.0 + 2.0 * (np.asarray(dec.win_len_bins, dtype=float) - float(np.min(dec.win_len_bins)))
	ax.scatter(dec.win_tc, dec.deltaA_win, s=sz, c="k", alpha=0.7)
	best = int(np.nanargmax(dec.deltaA_win))
	ax.scatter([dec.win_tc[best]], [dec.deltaA_win[best]], s=120, facecolors="none", edgecolors="r", lw=2)
	ax.axvspan(float(dec.chosen_window[0]), float(dec.chosen_window[1]), color="r", alpha=0.08)
	ax.set_title(str(title))
	ax.set_xlabel("window center time (s)")
	ax.set_ylabel("deltaA (A - A_shuf)")
	fig.savefig(out_path, dpi=220)
	plt.close(fig)
	print("saved:", out_path)


def _plot_fixed_plane_curve(*, t_sec: np.ndarray, dec: DecoderResult, out_path: Path) -> None:
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	t = np.asarray(t_sec, dtype=float).ravel()
	fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
	ax.plot(t, dec.A_fixed, c="k", lw=1.8, label="A(t)")
	ax.plot(t, dec.A_shuf_fixed, c="0.55", lw=1.6, ls="--", label="A_shuf(t)")
	ax.axvspan(float(dec.chosen_window[0]), float(dec.chosen_window[1]), color="r", alpha=0.08)
	ax.set_title("Fixed-plane A(t) vs A_shuf(t) (plane chosen on best window)")
	ax.set_xlabel("time (s)")
	ax.set_ylabel("accuracy")
	ax.set_ylim(0.0, 1.0)
	ax.legend(frameon=False, loc="best")
	fig.savefig(out_path, dpi=220)
	plt.close(fig)
	print("saved:", out_path)


if __name__ == "__main__":
	main()

