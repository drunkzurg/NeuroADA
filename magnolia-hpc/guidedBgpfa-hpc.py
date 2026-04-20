"""guidedBgpfa-hpc.py — decoder-guided bGPFA

This module is a *single-program* entrypoint intended to:
1) Build the trial-range tensor with this project's semantics.
2) Fit bGPFA (mgplvm-pytorch) with chosen hyperparameters.
3) Run a simple linear decoder on inferred latents.

Checkpoint/export semantics
---------------------------
This script does NOT checkpoint by "best decoder score".

It exports exactly one checkpoint per run: the final model state at `max_steps`.
Decoder evaluation during training (if enabled) is used only for logging/monitoring
and does not affect training length.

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
	d_fit: int = 10
	ell0_bins: float = 4.0
	rho: float = 2.0
	max_steps: int = 20000
	n_mc: int = 50
	lrate: float = 3e-3
	ard: bool = True
	learn_sigma: bool = False

	# Measurement noise settings
	sigma_within_behavior: bool = True
	sigma_scale: float = 1.0
	sigma_agg: Literal["rms", "mean"] = "rms"

	# Decoder-guided training (eval-only; no early stopping)
	# We evaluate the decoder every `steps_per_eval` training iterations.
	steps_per_eval: int = 40

	# Decoder guidance can be extremely expensive when using the full decoder
	# settings (nested CV per time bin + shuffles). By default, guidance uses a
	# capped "fast" decoder config, while final decoding uses the full decoder.
	# Set this True to unify guidance+final decoder settings.
	guidance_use_full_decoder: bool = False
	# python guidedBgpfa-hpc.py PFC_con_6.csv --rat-id 1 --guidance-full-decoder

# ============================================================
# Decoder hyperparameters
# ============================================================


@dataclass(frozen=True)
class DecoderConfig:
	"""Decoder/eval settings for trajectory-property channels.

	During training (callback), we evaluate each property using a *fixed post window*
	(`t_sec >= post_tmin_sec`) to keep the callback cheap.
	"""

	# Which trajectory-property channels to compute/decode.
	properties: tuple[str, ...] = ("distance", "speed", "accel", "curvature", "turn_angle", "flatness")

	# Channel construction settings.
	baseline_tmax_sec: float = 0.0
	post_tmin_sec: float = 0.0
	flatness_win_bins: int = 9
	eps: float = 1e-8
	win_agg: Literal["mean", "max"] = "mean"

	# CV + classifier settings.
	n_splits: int = 5
	lda_reg: float = 1e-3
	seed: int = 0
	# Best-effort CPU parallelism (used for per-property eval/curves).
	n_jobs: int | None = None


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

	last_eval_score: float | None = None
	last_eval_steps: int | None = None
	last_eval_state: dict[str, object] | None = None

	steps_hist: list[int] = []
	eval_idx_hist: list[int] = []
	prop_names = list(dec_cfg.properties)
	prop_auc_hist: dict[str, list[float]] = {str(p): [] for p in prop_names}

	# Use a cheaper decoder during training guidance to keep runtime reasonable.
	# Final decode (after export checkpoint) uses the full dec_cfg.
	if bool(cfg.guidance_use_full_decoder):
		guidance_dec_cfg = dec_cfg
	else:
		guidance_dec_cfg = DecoderConfig(
			properties=tuple(str(p) for p in dec_cfg.properties),
			baseline_tmax_sec=float(dec_cfg.baseline_tmax_sec),
			post_tmin_sec=float(dec_cfg.post_tmin_sec),
			flatness_win_bins=int(dec_cfg.flatness_win_bins),
			eps=float(dec_cfg.eps),
			win_agg=str(dec_cfg.win_agg),
			n_splits=int(min(3, int(dec_cfg.n_splits))),
			lda_reg=float(dec_cfg.lda_reg),
			seed=int(dec_cfg.seed),
			n_jobs=int(dec_cfg.n_jobs) if dec_cfg.n_jobs is not None else None,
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

	def _eval_cb(mod_cb, i: int, loss_val) -> bool:
		"""Periodic decoder evaluation callback.

		This callback never stops training; it only records decoder scores/windows
		for monitoring.
		"""
		if not bool(enable_decoder_guidance):
			return False
		nonlocal last_eval_score, last_eval_steps, last_eval_state
		step = int(i) + 1
		# Only evaluate decoder at the configured cadence OR on the final step.
		if (step % int(steps_per_eval) != 0) and (step != int(max_steps)):
			return False

		# Extract latents + ARD order.
		lat_mu = mod.lat_dist.lat_mu.detach().cpu().numpy().astype(float)  # (n_trials,T,d)
		dim_scales = mod.obs.dim_scale.detach().cpu().numpy().flatten().astype(float)
		order = np.argsort(-dim_scales)
		dims = _choose_top3_dims(order=np.asarray(order, dtype=int), d_fit=int(d_fit_eff))

		# Compute trajectory-property channels (n_trials,T) and decode each property
		# over a fixed post window for a cheap monitoring signal.
		y = np.asarray(press_mask, dtype=int).ravel()
		channels = _compute_property_channels_from_latents(
			lat_mu=lat_mu,
			t_sec=np.asarray(t_sec, dtype=float),
			dims=dims,
			cfg=guidance_dec_cfg,
		)
		post_mask = _post_mask_from_t(np.asarray(t_sec, dtype=float), post_tmin_sec=float(guidance_dec_cfg.post_tmin_sec))

		# Parallelize across properties when beneficial.
		max_workers = _resolve_n_jobs(guidance_dec_cfg.n_jobs, default_cap=len(prop_names))
		if max_workers > 1 and len(prop_names) > 1:
			with ThreadPoolExecutor(max_workers=max_workers) as ex:
				futs = {
					ex.submit(
						_decode_post_auc_1d,
						channels[str(p)],
						y,
						post_mask,
						str(guidance_dec_cfg.win_agg),
						int(guidance_dec_cfg.n_splits),
						int(guidance_dec_cfg.seed),
						float(guidance_dec_cfg.lda_reg),
					): str(p)
					for p in prop_names
					if str(p) in channels
				}
				prop_auc_now = {name: float(f.result()) for (f, name) in futs.items()}
		else:
			prop_auc_now = {
				str(p): float(
					_decode_post_auc_1d(
						channels[str(p)],
						y,
						post_mask,
						str(guidance_dec_cfg.win_agg),
						int(guidance_dec_cfg.n_splits),
						int(guidance_dec_cfg.seed),
						float(guidance_dec_cfg.lda_reg),
					)
				)
				for p in prop_names
				if str(p) in channels
			}

		score = float(np.nanmean([prop_auc_now.get(str(p), np.nan) for p in prop_names]))

		state_now = _state_dict_cpu()
		last_eval_state = dict(state_now)
		last_eval_steps = int(step)
		last_eval_score = float(score)

		# Update history.
		eval_idx = int(len(eval_idx_hist) + 1)
		eval_idx_hist.append(int(eval_idx))
		steps_hist.append(int(step))
		for p in prop_names:
			prop_auc_hist[str(p)].append(float(prop_auc_now.get(str(p), np.nan)))

		# Log one row per property.
		for p in prop_names:
			auc_p = float(prop_auc_now.get(str(p), np.nan))
			_log_line(
				"\t".join(
					[
						str(log_prefix),
						str(int(eval_idx)),
						str(int(step)),
						str(p),
						f"{float(auc_p):.6g}",
						f"{int(dims[0])},{int(dims[1])},{int(dims[2])}",
					]
				)
			)
		return False

	train_ps = mgp.crossval.training_params(
		max_steps=int(max_steps),
		n_mc=int(cfg.n_mc),
		lrate=float(cfg.lrate),
		callback=(_eval_cb if bool(enable_decoder_guidance) else None),
		print_every=np.nan,
	)
	_ = mgp.crossval.train_model(mod, data, train_ps)

	# Export always reflects the final model state at max_steps.
	export_state = _state_dict_cpu()
	export_steps = int(max_steps)
	export_score = float(last_eval_score) if (last_eval_steps is not None and int(last_eval_steps) == int(max_steps) and last_eval_score is not None) else None
	export_reason = "max_steps"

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
		"steps_total": int(max_steps),
		"guided_steps_per_eval": int(steps_per_eval),
		"guided_export_reason": str(export_reason) if export_reason is not None else None,
		"guided_export_steps": int(export_steps) if export_steps is not None else None,
		"guided_export_score": float(export_score) if export_score is not None else None,
		"decoder_guidance_enabled": bool(enable_decoder_guidance),
		"decoder_skip_reason": (str(decoder_skip_reason) if decoder_skip_reason is not None else None),
		"checkpoint_export_path": str(ckpt_export_path) if ckpt_export_path is not None else None,
		"dim_scales": dim_scales.astype(float),
	}

	# Per-dimension variance metrics for post-hoc normalization.
	# NOTE: This is a trace-of-covariance heuristic computed from the posterior mean
	# latents and the learned linear observation model (not a unique variance
	# decomposition when dims are correlated).
	try:
		obs_scale = float(np.asarray(mod.obs.scale.detach().cpu().numpy()).reshape(-1)[0])
		q_mu = mod.obs.q_mu.detach().cpu().numpy().astype(float)
		neuron_scale = mod.obs.neuron_scale.detach().cpu().numpy().reshape(-1).astype(float)
		ve = _compute_dim_variance_explained_trace(
			Y_trials=np.asarray(Y_trials, dtype=float),
			lat_mu=np.asarray(lat_mu_best, dtype=float),
			obs_scale=float(obs_scale),
			dim_scales=np.asarray(dim_scales, dtype=float),
			q_mu=np.asarray(q_mu, dtype=float),
			neuron_scale=np.asarray(neuron_scale, dtype=float),
			sigma_cells=np.asarray(sigma_cells, dtype=float) if sigma_cells is not None else None,
		)
		model_info.update(ve)
	except Exception as e:
		model_info["dim_var_explained_error"] = f"{type(e).__name__}: {e}"

	# Save history into model_info for export.
	model_info["guided_history_eval_idx"] = np.asarray(eval_idx_hist, dtype=int)
	model_info["guided_history_steps"] = np.asarray(steps_hist, dtype=int)
	model_info["guided_properties"] = np.asarray([str(p) for p in prop_names], dtype=str)
	for p in prop_names:
		model_info[f"guided_history_{str(p)}_auc"] = np.asarray(prop_auc_hist.get(str(p), []), dtype=float)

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


def export_guided_outputs(*, out_dir: Path, subject: SubjectSpec, cfg: GuidedRunConfig, fit: BgpfaFitResult) -> None:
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

	# 2) latentDL-style artifacts (property channels + decoding + plots)
	latentdl_root = _ensure_dir(Path(out_dir) / "latentDL" / str(out_stem))
	train_dir = _ensure_dir(latentdl_root / "training")
	final_dir = _ensure_dir(latentdl_root / "final")
	final_mean_dir = _ensure_dir(final_dir / "mean_curves")

	# 2a) Training curves (per property): decoding AUC over steps.
	model_info = fit.model_info or {}
	props = _guided_properties_from_model_info(model_info)
	if not props:
		props = [str(p) for p in cfg.decoder.properties]
	steps = np.asarray(model_info.get("guided_history_steps", []), dtype=int)
	for p in props:
		auc_hist = np.asarray(model_info.get(f"guided_history_{str(p)}_auc", []), dtype=float)
		_plot_property_training_curve(
			steps=steps,
			auc=auc_hist,
			out_path=train_dir / f"{out_stem}__train_auc__{str(p)}.png",
			title=f"Train monitor AUC | {p} | {out_stem}",
		)

	# 2b) Final model: compute per-trial time-series property channels.
	dims_final = _choose_top3_dims(order=np.asarray(fit.order, dtype=int), d_fit=int(fit.lat_mu.shape[-1]))
	channels_final = _compute_property_channels_from_latents(
		lat_mu=np.asarray(fit.lat_mu, dtype=float),
		t_sec=np.asarray(fit.t_sec, dtype=float),
		dims=dims_final,
		cfg=cfg.decoder,
	)
	y = np.asarray(fit.press_mask, dtype=bool).astype(int).ravel()

	# 2c) Final mean±SEM curves per property.
	for p in props:
		if str(p) not in channels_final:
			continue
		_plot_property_mean_curve(
			t_sec=np.asarray(fit.t_sec, dtype=float),
			x=channels_final[str(p)],
			y=y,
			out_path=final_mean_dir / f"{out_stem}__mean_sem__{str(p)}.png",
			title=f"Final mean±SEM | {p} | {out_stem}",
		)

	# 2d) Final model: ARD dim scales vs latent mean scale (MIT example style).
	_plot_dim_scale_vs_latent_mean_scale(
		lat_mu=np.asarray(fit.lat_mu, dtype=float),
		dim_scales=np.asarray(model_info.get("dim_scales", []), dtype=float),
		out_path=final_dir / f"{out_stem}__log_sd_vs_latent_mean_scale.png",
		title=f"Final log(s_d) vs latent mean scale | {out_stem}",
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
	"""Return whether K-fold decoding can run (outer folds only)."""
	y = np.asarray(y, dtype=int).ravel()
	try:
		folds = _stratified_kfold_indices(y, int(cfg.n_splits), np.random.default_rng(int(cfg.seed)))
	except Exception as e:
		return False, f"outer_cv: {type(e).__name__}: {e}"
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
	parser.add_argument(
		"--guidance-full-decoder",
		action="store_true",
		help="Use full decoder settings during training guidance (slower; default uses capped fast guidance)",
	)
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
		bgpfa=BgpfaConfig(
			max_steps=int(args.max_steps),
			steps_per_eval=int(args.steps_per_eval),
			guidance_use_full_decoder=bool(args.guidance_full_decoder),
		),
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
			f.write("run\teval\tsteps\tprop\tauc\tdims\n")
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
				+ f"max_steps={cfg.bgpfa.max_steps} steps_per_eval={cfg.bgpfa.steps_per_eval}\n"
			)
			f.write(
				"# decoder: "
				+ f"properties={list(cfg.decoder.properties)} win_agg={cfg.decoder.win_agg} "
				+ f"baseline_tmax_sec={cfg.decoder.baseline_tmax_sec} post_tmin_sec={cfg.decoder.post_tmin_sec} flatness_win_bins={cfg.decoder.flatness_win_bins} "
				+ f"n_splits={cfg.decoder.n_splits} lda_reg={cfg.decoder.lda_reg} seed={cfg.decoder.seed} n_jobs={cfg.decoder.n_jobs}\n"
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

		# 3) Export
		export_guided_outputs(out_dir=run_paths.run_dir, subject=subj, cfg=cfg, fit=fit)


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


def _resolve_n_jobs(n_jobs: int | None, *, default_cap: int) -> int:
	"""Resolve a reasonable thread count for CPU-parallel work."""
	if n_jobs is None:
		slurm = os.environ.get("SLURM_CPUS_PER_TASK")
		if slurm:
			try:
				return int(max(1, min(int(slurm), int(default_cap))))
			except Exception:
				pass
		cpu = os.cpu_count() or 1
		return int(max(1, min(int(cpu), int(default_cap))))
	try:
		return int(max(1, min(int(n_jobs), int(default_cap))))
	except Exception:
		return 1


def _rankdata_average_ties(x: np.ndarray) -> np.ndarray:
	"""Return 1-based ranks with average ranks for ties."""
	x = np.asarray(x, dtype=float).ravel()
	n = int(x.size)
	if n == 0:
		return np.zeros((0,), dtype=float)
	order = np.argsort(x, kind="mergesort")
	xs = x[order]
	ranks = np.empty((n,), dtype=float)
	i = 0
	while i < n:
		j = i + 1
		while j < n and float(xs[j]) == float(xs[i]):
			j += 1
		avg_rank = 0.5 * (float(i + 1) + float(j))
		ranks[order[i:j]] = float(avg_rank)
		i = j
	return ranks


def auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
	"""Compute ROC-AUC for binary labels using rank statistic (no sklearn)."""
	y_true = np.asarray(y_true, dtype=int).ravel()
	y_score = np.asarray(y_score, dtype=float).ravel()
	if int(y_true.size) != int(y_score.size):
		raise ValueError("y_true/y_score size mismatch")
	pos = y_true > 0
	neg = ~pos
	n_pos = int(np.sum(pos))
	n_neg = int(np.sum(neg))
	if n_pos < 1 or n_neg < 1:
		return float("nan")
	ranks = _rankdata_average_ties(y_score)
	sum_ranks_pos = float(np.sum(ranks[pos]))
	u_pos = sum_ranks_pos - (n_pos * (n_pos + 1) / 2.0)
	auc = u_pos / float(max(1, n_pos * n_neg))
	return float(auc)


def _choose_top3_dims(*, order: np.ndarray, d_fit: int) -> tuple[int, int, int]:
	"""Choose 3 latent dims using ARD order (fallback to 0,1,2)."""
	if int(d_fit) < 1:
		return (0, 0, 0)
	ord = np.asarray(order, dtype=int).ravel()
	if int(ord.size) >= 3:
		idx = [int(x) for x in ord[:3].tolist()]
	else:
		idx = [0, 1, 2]
	idx = [int(np.clip(i, 0, max(0, int(d_fit) - 1))) for i in idx]
	# Ensure length 3.
	while len(idx) < 3:
		idx.append(int(idx[-1] if idx else 0))
	return (int(idx[0]), int(idx[1]), int(idx[2]))


def _post_mask_from_t(t_sec: np.ndarray, *, post_tmin_sec: float) -> np.ndarray:
	t = np.asarray(t_sec, dtype=float).ravel()
	mask = t >= float(post_tmin_sec)
	if int(np.sum(mask)) < 3:
		# Fallback: use all bins (keeps evaluation from hard-failing).
		mask = np.ones((int(t.size),), dtype=bool)
	return mask.astype(bool)


def _flatness_score(x: np.ndarray, *, eps: float) -> float:
	"""Rotation-invariant flatness in [0,1] based on best-fit plane thickness."""
	x = np.asarray(x, dtype=float)
	if x.ndim != 2 or int(x.shape[1]) != 3:
		return float("nan")
	M = int(x.shape[0])
	if M < 3:
		return float("nan")
	xc = x - np.mean(x, axis=0, keepdims=True)
	C = (xc.T @ xc) / float(max(1, M))
	try:
		evals = np.linalg.eigvalsh(C)
	except np.linalg.LinAlgError:
		return float("nan")
	evals = np.sort(np.maximum(evals, 0.0))
	s = float(np.sum(evals))
	if s <= float(eps):
		return float("nan")
	thickness = float(evals[0] / s)
	return float(1.0 - thickness)


def _sliding_window_flatness(x: np.ndarray, *, win_bins: int, eps: float) -> np.ndarray:
	"""Compute flatness(t) over a centered sliding window.

	x: (n_trials,T,3) baseline-centered.
	"""
	x = np.asarray(x, dtype=float)
	if x.ndim != 3 or int(x.shape[2]) != 3:
		raise ValueError("x must be (n_trials,T,3)")
	n, T, _ = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
	win = int(max(3, int(win_bins)))
	if win % 2 == 0:
		win += 1
	h = win // 2
	out = np.zeros((n, T), dtype=float)
	for t in range(T):
		i0 = int(max(0, t - h))
		i1 = int(min(T, t + h + 1))
		for i in range(n):
			out[i, t] = float(_flatness_score(x[i, i0:i1, :], eps=float(eps)))
	return out


def _compute_property_channels_from_latents(
	*,
	lat_mu: np.ndarray,
	t_sec: np.ndarray,
	dims: tuple[int, int, int],
	cfg: DecoderConfig,
) -> dict[str, np.ndarray]:
	"""Compute per-trial time-series channels for trajectory properties.

	Returns a dict of {property_name: array(n_trials,T)}.
	"""
	lat_mu = np.asarray(lat_mu, dtype=float)
	t = np.asarray(t_sec, dtype=float).ravel()
	if lat_mu.ndim != 3:
		raise ValueError("lat_mu must be (n_trials,T,d)")
	n_trials, T, d_fit = (int(lat_mu.shape[0]), int(lat_mu.shape[1]), int(lat_mu.shape[2]))
	if int(t.size) != int(T):
		t = np.arange(T, dtype=float)
	dd = np.asarray([int(dims[0]), int(dims[1]), int(dims[2])], dtype=int)
	dd = np.clip(dd, 0, max(0, int(d_fit) - 1))
	lat3 = np.asarray(lat_mu[:, :, dd], dtype=float)  # (n_trials,T,3)

	# Baseline-center by per-trial mean over baseline window.
	baseline_mask = t <= float(cfg.baseline_tmax_sec)
	if int(np.sum(baseline_mask)) < 2:
		baseline_mask = np.zeros((int(T),), dtype=bool)
		baseline_mask[: min(2, int(T))] = True
	base = np.mean(lat3[:, baseline_mask, :], axis=1, keepdims=True)
	x = lat3 - base

	# Determine which properties are needed.
	props = {str(p) for p in (cfg.properties or ())}
	need_all = not bool(props)
	need_distance = need_all or ("distance" in props)
	need_speed = need_all or ("speed" in props)
	need_accel = need_all or ("accel" in props)
	need_curvature = need_all or ("curvature" in props)
	need_turn = need_all or ("turn_angle" in props)
	need_flatness = need_all or ("flatness" in props)

	out: dict[str, np.ndarray] = {}

	# Distance from baseline.
	if need_distance:
		out["distance"] = np.asarray(np.linalg.norm(x, axis=2), dtype=float)

	# Derivatives using actual time spacing (fallback to uniform bins).
	need_v = need_speed or need_accel or need_curvature or need_turn
	need_a = need_accel or need_curvature
	if need_v:
		try:
			v = np.gradient(x, t, axis=1)
		except Exception:
			v = np.gradient(x, axis=1)
		if need_a:
			try:
				a = np.gradient(v, t, axis=1)
			except Exception:
				a = np.gradient(v, axis=1)

		if need_speed or need_curvature:
			speed = np.linalg.norm(v, axis=2)
			if need_speed:
				out["speed"] = np.asarray(speed, dtype=float)
		else:
			speed = None

		if need_accel:
			out["accel"] = np.asarray(np.linalg.norm(a, axis=2), dtype=float)

		if need_curvature:
			# Curvature magnitude: ||v x a|| / ||v||^3
			cross = np.cross(v, a, axis=2)
			num = np.linalg.norm(cross, axis=2)
			spd = speed if speed is not None else np.linalg.norm(v, axis=2)
			den = np.maximum(np.power(np.maximum(spd, float(cfg.eps)), 3.0), float(cfg.eps))
			out["curvature"] = np.asarray(num / den, dtype=float)

		if need_turn:
			# Turn severity: angle between consecutive velocity vectors (radians)
			turn_angle = np.zeros((n_trials, T), dtype=float)
			v1 = v[:, 1:, :]
			v0 = v[:, :-1, :]
			dot = np.sum(v1 * v0, axis=2)
			n1 = np.linalg.norm(v1, axis=2)
			n0 = np.linalg.norm(v0, axis=2)
			den2 = np.maximum(n1 * n0, float(cfg.eps))
			cc = np.clip(dot / den2, -1.0, 1.0)
			turn_angle[:, 1:] = np.arccos(cc)
			out["turn_angle"] = np.asarray(turn_angle, dtype=float)

	if need_flatness:
		out["flatness"] = np.asarray(
			_sliding_window_flatness(x, win_bins=int(cfg.flatness_win_bins), eps=float(cfg.eps)),
			dtype=float,
		)

	# If a property list was provided, filter strictly to it.
	if props:
		out = {k: v for (k, v) in out.items() if str(k) in props}
	return out


def _decode_post_auc_1d(
	x: np.ndarray,
	y: np.ndarray,
	post_mask: np.ndarray,
	agg: str,
	n_splits: int,
	seed: int,
	lda_reg: float,
) -> float:
	"""K-fold AUC on a single channel aggregated over the post window."""
	x = np.asarray(x, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	mask = np.asarray(post_mask, dtype=bool).ravel()
	if x.ndim != 2:
		raise ValueError("x must be (n_trials,T)")
	if int(x.shape[0]) != int(y.size):
		raise ValueError("x/y size mismatch")
	if int(mask.size) != int(x.shape[1]):
		mask = np.ones((int(x.shape[1]),), dtype=bool)
	if int(np.sum(mask)) < 2:
		mask = np.ones((int(x.shape[1]),), dtype=bool)
	if str(agg).lower() == "max":
		feat = np.nanmax(x[:, mask], axis=1)
	else:
		feat = np.nanmean(x[:, mask], axis=1)
	Xf = np.asarray(feat, dtype=float)[:, None]
	try:
		folds = _stratified_kfold_indices(y, int(n_splits), np.random.default_rng(int(seed)))
	except Exception:
		return float("nan")
	auc_folds: list[float] = []
	for tr, te in folds:
		try:
			w, b = _fit_lda_binary(Xf[tr], y[tr], reg=float(lda_reg), prior="equal")
			score = (Xf[te] @ w) + float(b)
			auc_folds.append(float(auc_roc(y[te], score)))
		except Exception:
			auc_folds.append(float("nan"))
	return float(np.nanmean(np.asarray(auc_folds, dtype=float)))


def _guided_properties_from_model_info(model_info: dict[str, object] | None) -> list[str]:
	if not model_info:
		return []
	props = model_info.get("guided_properties")
	if props is None:
		return []
	try:
		arr = np.asarray(props)
		return [str(x) for x in arr.tolist()]
	except Exception:
		return []


def _plot_property_training_curve(*, steps: np.ndarray, auc: np.ndarray, out_path: Path, title: str) -> None:
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	steps = np.asarray(steps, dtype=float).ravel()
	auc = np.asarray(auc, dtype=float).ravel()
	fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
	if int(steps.size) > 0 and int(auc.size) == int(steps.size):
		ax.plot(steps, auc, "-o", ms=3.5, lw=1.5, c="k")
		ax.set_ylim(0.0, 1.0)
		ax.set_xlabel("training step")
		ax.set_ylabel("AUC")
		ax.set_title(str(title))
		ax.grid(True, alpha=0.25)
	else:
		ax.set_title(str(title) + " (no history)")
		ax.set_axis_off()
	fig.savefig(out_path, dpi=220)
	plt.close(fig)
	print("saved:", out_path)


def _plot_property_mean_curve(*, t_sec: np.ndarray, x: np.ndarray, y: np.ndarray, out_path: Path, title: str) -> None:
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	t = np.asarray(t_sec, dtype=float).ravel()
	x = np.asarray(x, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	if x.ndim != 2:
		raise ValueError("x must be (n_trials,T)")
	if int(t.size) != int(x.shape[1]):
		t = np.arange(int(x.shape[1]), dtype=float)
	pos = y > 0
	neg = ~pos

	def _mean_sem(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		A = np.asarray(A, dtype=float)
		m = np.nanmean(A, axis=0)
		s = np.nanstd(A, axis=0, ddof=0)
		n = int(A.shape[0])
		sem = s / float(max(1, int(n)) ** 0.5)
		return m, sem

	fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
	if int(np.sum(pos)) >= 1:
		m1, e1 = _mean_sem(x[pos, :])
		ax.plot(t, m1, c="C3", lw=2.0, label="press")
		ax.fill_between(t, m1 - e1, m1 + e1, color="C3", alpha=0.18, linewidth=0)
	if int(np.sum(neg)) >= 1:
		m0, e0 = _mean_sem(x[neg, :])
		ax.plot(t, m0, c="C0", lw=2.0, label="no-press")
		ax.fill_between(t, m0 - e0, m0 + e0, color="C0", alpha=0.18, linewidth=0)
	ax.set_title(str(title))
	ax.set_xlabel("time (s)")
	ax.set_ylabel("channel value")
	ax.grid(True, alpha=0.25)
	ax.legend(frameon=False, loc="best")
	fig.savefig(out_path, dpi=220)
	plt.close(fig)
	print("saved:", out_path)


def _plot_dim_scale_vs_latent_mean_scale(*, lat_mu: np.ndarray, dim_scales: np.ndarray, out_path: Path, title: str) -> None:
	"""Plot log(ARD scale) vs latent mean scale for the final model.

	This mirrors the MIT bGPFA example notebook's diagnostic scatter, but uses the
	posterior mean latents (lat_mu) that we already export.
	"""
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	X = np.asarray(lat_mu, dtype=float)
	if X.ndim != 3:
		raise ValueError("lat_mu must be (n_trials,T,d_fit)")
	# RMS magnitude of the posterior mean per dimension.
	nus = np.sqrt(np.nanmean(X**2, axis=(0, 1)))
	sd = np.asarray(dim_scales, dtype=float).ravel()
	if int(sd.size) != int(nus.size):
		# Best-effort fallback: plot nus vs index if scales are missing.
		sd = np.full((int(nus.size),), np.nan, dtype=float)
	log_sd = np.log(np.maximum(sd, 1e-12))

	fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
	if int(nus.size) > 0:
		ax.scatter(log_sd, nus, c="k", marker="x", s=80, linewidths=1.8)
		ax.set_xlabel(r"$\\log\, s_d$")
		ax.set_ylabel("latent mean scale (RMS)")
		ax.set_title(str(title))
		ax.grid(True, alpha=0.25)
	else:
		ax.set_title(str(title) + " (no dims)")
		ax.set_axis_off()
	fig.savefig(out_path, dpi=220)
	plt.close(fig)
	print("saved:", out_path)


def _compute_dim_variance_explained_trace(
	*,
	Y_trials: np.ndarray,
	lat_mu: np.ndarray,
	obs_scale: float,
	dim_scales: np.ndarray,
	q_mu: np.ndarray,
	neuron_scale: np.ndarray,
	sigma_cells: np.ndarray | None,
) -> dict[str, object]:
	"""Compute simple per-dimension variance metrics in data space.

	We flatten (trial,time) into observations and treat the learned model as a
	linear factorization of the centered data.

	Returned "variance explained" is a *trace-of-covariance heuristic* per dim:
		trace(Cov(mu_d)) / trace(Cov(Y_centered))
	where mu_d is the predicted mean contribution from latent dim d alone.

	Notes
	-----
	- This is computed from posterior mean latents only (no uncertainty).
	- If latent dims are correlated, variance is not uniquely attributable; this
	  reports the marginal per-dimension contribution (ignores cross-cov terms).
	"""
	Y = np.asarray(Y_trials, dtype=float)
	X = np.asarray(lat_mu, dtype=float)
	if Y.ndim != 3:
		raise ValueError("Y_trials must be (n_trials,n_cells,T)")
	if X.ndim != 3:
		raise ValueError("lat_mu must be (n_trials,T,d_fit)")
	n_trials, n_cells, T = (int(Y.shape[0]), int(Y.shape[1]), int(Y.shape[2]))
	if int(X.shape[0]) != int(n_trials) or int(X.shape[1]) != int(T):
		raise ValueError("Y_trials and lat_mu trial/time axes must match")
	d_fit = int(X.shape[2])

	# Center the observed data per neuron and compute trace(Cov(Y)).
	Y_flat = np.transpose(Y, (1, 0, 2)).reshape(int(n_cells), int(n_trials * T))
	Y_flat = np.asarray(Y_flat, dtype=float)
	Yc = Y_flat - np.nanmean(Y_flat, axis=1, keepdims=True)
	var_y_per_neuron = np.nanvar(Yc, axis=1, ddof=0)
	y_var_trace = float(np.nansum(var_y_per_neuron))

	# Effective loading matrix for the mean: W = (neuron_scale*q_mu_mean) * (obs_scale*dim_scales).
	q = np.asarray(q_mu, dtype=float)
	if q.ndim != 3:
		raise ValueError("q_mu must be (n_samples_or_1, n_cells, d_fit)")
	q_mean = np.nanmean(q, axis=0)  # (n_cells, d_fit)
	if int(q_mean.shape[0]) != int(n_cells):
		raise ValueError("q_mu n_cells does not match Y_trials")
	if int(q_mean.shape[1]) != int(d_fit):
		raise ValueError("q_mu d_fit does not match lat_mu")

	ns = np.asarray(neuron_scale, dtype=float).reshape(-1)
	if int(ns.size) != int(n_cells):
		raise ValueError("neuron_scale length does not match Y_trials n_cells")
	q_eff = ns[:, None] * q_mean  # (n_cells, d_fit)

	sd = np.asarray(dim_scales, dtype=float).reshape(-1)
	if int(sd.size) != int(d_fit):
		raise ValueError("dim_scales length does not match lat_mu d_fit")
	s = float(obs_scale)
	W = q_eff * (s * sd[None, :])  # (n_cells, d_fit)

	# Unit-step effect size in neural space for each dim (trace contribution if Var(x_d)=1).
	unit_effect_sq = np.nansum(np.square(W), axis=0)  # (d_fit,)
	unit_effect_l2 = np.sqrt(np.maximum(unit_effect_sq, 0.0))

	# Latent variance across the dataset (trial,time).
	X_flat = X.reshape(int(n_trials * T), int(d_fit))
	Xc = X_flat - np.nanmean(X_flat, axis=0, keepdims=True)
	lat_var = np.nanvar(Xc, axis=0, ddof=0)

	# Trace variance of each dim's predicted mean contribution.
	mu_var_trace = lat_var * unit_effect_sq
	mu_var_trace_ratio_y = mu_var_trace / y_var_trace if (np.isfinite(y_var_trace) and y_var_trace > 0) else np.full_like(mu_var_trace, np.nan)

	out: dict[str, object] = {
		"y_var_trace": float(y_var_trace),
		"dim_lat_var": np.asarray(lat_var, dtype=float),
		"dim_unit_neural_effect_l2": np.asarray(unit_effect_l2, dtype=float),
		"dim_unit_neural_effect_sq": np.asarray(unit_effect_sq, dtype=float),
		"dim_mu_var_trace": np.asarray(mu_var_trace, dtype=float),
		"dim_var_explained_trace_ratio_y": np.asarray(mu_var_trace_ratio_y, dtype=float),
	}

	# Optional: noise-normalized unit effect (Mahalanobis w.r.t. diagonal noise).
	if sigma_cells is not None:
		sig = np.asarray(sigma_cells, dtype=float).reshape(-1)
		if int(sig.size) == int(n_cells):
			inv_var = 1.0 / np.maximum(np.square(sig), 1e-12)
			unit_effect_sq_noise = np.nansum(np.square(W) * inv_var[:, None], axis=0)
			out["dim_unit_effect_sq_noise_norm"] = np.asarray(unit_effect_sq_noise, dtype=float)
			out["dim_unit_effect_l2_noise_norm"] = np.sqrt(np.maximum(np.asarray(unit_effect_sq_noise, dtype=float), 0.0))
			out["noise_var_trace"] = float(np.nansum(np.square(sig)))
	return out





if __name__ == "__main__":
	main()

