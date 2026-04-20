"""unifiedBgpfa-hpc.py — unified multi-rat bGPFA (mgplvm-pytorch)

Goal
----
Fit one bGPFA model in a *unified* observation space built by concatenating
neurons/cells across many rats.

Important semantic constraints (must match this repo):
- CSV is headerless rows:
	[rat_id, unit_id, trial_num, trial_type, behavior, bin_1, ..., bin_T]
- trial_type: 1=DS+, 0=DS-
- behavior: 1=press, 0=no-press
- Cells are defined by *trial_num reset* semantics (ignore unit_id):
	a new cell starts when trial_num decreases vs previous row (within a rat).

Unified-tensor construction
---------------------------
mgplvm expects a rectangular tensor with the *same* neuron dimension for every
trial. To avoid any “missing neuron” problem, we build one *super-trial* per
trial_num by concatenating each rat’s neural vector for that trial_num.

Concretely:
- Choose a trial_num set that is present for *all included rats* after filtering
  (trial range + DS mode).
- For each rat, build Y_rat with shape (n_trials, n_cells_rat, T).
- Concatenate along the neuron axis:
	Y_unified = concat_rats(Y_rat, axis=1)  -> (n_trials, n_cells_total, T)

Noise (sigma) options
---------------------
mgplvm Gaussian likelihood supports per-neuron sigma (shape: n_cells_total).

We provide two sigma scopes:
- per-neuron: sigma for each neuron/cell is computed *only from that neuron* as
  a weighted average of press/no-press standard deviations.
- per-rat: one shared sigma per rat; all that rat’s neurons share the same
  value.

Checkpoint/export semantics
---------------------------
This script exports exactly one checkpoint per run: the final model state at
`max_steps`.

Example
-------
python magnolia-hpc/unifiedBgpfa-hpc.py PFC_con_6.csv PFC_str_6.csv \
  --group all --trial-min 51 --trial-max 150 --ds-trial-type plus \
  --sigma-scope per-neuron --learn-sigma --max-steps 3000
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Defaults / conventions (keep consistent across scripts)
# ============================================================

BIN_MS: int = 50
TIME_START_SEC: float = -1.0
CSV_N_META_COLS: int = 5

# Resolved via _resolve_input_path (cwd first, then this script directory).
DEFAULT_CSV_PATHS: list[str] = ["PFC_con_6.csv", "PFC_str_6.csv"]

# Extinction defaults (per user request)
DEFAULT_TRIAL_MIN: int = 51
DEFAULT_TRIAL_MAX: int = 150
DEFAULT_DS_TRIAL_TYPE: Literal["plus", "minus", "both"] = "plus"
DEFAULT_TMIN_SEC: float | None = -1.0
DEFAULT_TMAX_SEC: float | None = 3.5

# Output directory (relative to this script). All run artifacts are written here.
DEFAULT_RUNS_DIRNAME: str = "runs"


# ============================================================
# Config dataclasses
# ============================================================


@dataclass(frozen=True)
class TrialSelection:
	trial_min: int = int(DEFAULT_TRIAL_MIN)
	trial_max: int = int(DEFAULT_TRIAL_MAX)
	ds_trial_type: Literal["plus", "minus", "both"] = str(DEFAULT_DS_TRIAL_TYPE)  # type: ignore[assignment]
	tmin_sec: float | None = DEFAULT_TMIN_SEC
	tmax_sec: float | None = DEFAULT_TMAX_SEC


@dataclass(frozen=True)
class BgpfaConfig:
	# Reasonable defaults consistent with repo scripts (bgpfaRangeTrial/alignment)
	d_fit: int = 12
	ell0_bins: float = float(200 / BIN_MS)
	rho: float = 2.0
	max_steps: int = 20000
	n_mc: int = 50
	lrate: float = 3e-2
	ard: bool = True
	learn_sigma: bool = True

	# Measurement noise settings
	sigma_scale: float = 1.0
	sigma_agg: Literal["rms", "mean"] = "rms"

	# Logging
	print_every: int = 100


@dataclass(frozen=True)
class SubjectSpec:
	csv_path: Path
	rat_id: int
	group: str
	subject_id: str


@dataclass(frozen=True)
class UnifiedRunConfig:
	selection: TrialSelection
	bgpfa: BgpfaConfig
	subjects: list[SubjectSpec]

	sigma_scope: Literal["per-neuron", "per-rat"] = "per-neuron"
	runs_dir: str | None = None
	run_id: str | None = None
	n_jobs: int | None = None
	seed: int = 0


@dataclass(frozen=True)
class RunPaths:
	runs_dir: Path
	run_id: str
	run_dir: Path
	checkpoints_dir: Path
	logs_path: Path


@dataclass(frozen=True)
class SubjectBlock:
	subject: SubjectSpec
	Y_trials: np.ndarray  # (n_trials, n_cells, T)
	t_sec: np.ndarray  # (T,)
	trial_nums: np.ndarray  # (n_trials,)
	behavior: np.ndarray  # (n_trials,)
	press_mask: np.ndarray  # (n_trials,)
	trial_type: np.ndarray  # (n_trials,)
	cell_ids: np.ndarray  # (n_cells,) within-subject

	sigma_cells_per_neuron: np.ndarray  # (n_cells,)
	sigma_mode: str


@dataclass(frozen=True)
class UnifiedFitResult:
	lat_mu: np.ndarray  # (n_trials, T, d_fit)
	order: np.ndarray  # (d_fit,)
	dim_scales: np.ndarray  # (d_fit,)
	t_sec: np.ndarray  # (T,)
	trial_nums: np.ndarray  # (n_trials,)
	sigma_cells_init: np.ndarray  # (n_cells_total,)
	model_info: dict[str, object]
	checkpoint_export_path: str | None


# ============================================================
# Orchestration
# ============================================================


def main() -> None:
	cfg = _build_config_from_cli()
	run_unified_bgpfa(cfg)


def run_unified_bgpfa(cfg: UnifiedRunConfig) -> None:
	run_paths = _resolve_run_paths(runs_dir_arg=cfg.runs_dir, run_id_arg=cfg.run_id)
	_write_run_metadata(run_dir=run_paths.run_dir, run_id=run_paths.run_id, cfg=cfg, argv=sys.argv)

	# Consolidated log file.
	logs_path = run_paths.logs_path
	if not logs_path.exists():
		_write_text(logs_path, "unifiedBgpfa logs (append-only)\n")

	def _log(msg: str) -> None:
		ts = time.strftime("%Y-%m-%d %H:%M:%S")
		line = f"[{ts}] {msg}"
		print(line)
		with open(logs_path, "a", encoding="utf-8") as f:
			f.write(line + "\n")

	_log(f"subjects: {len(cfg.subjects)} | sigma_scope={cfg.sigma_scope} | seed={cfg.seed}")
	_log(
		"selection: "
		+ f"trials={cfg.selection.trial_min}-{cfg.selection.trial_max} "
		+ f"ds={cfg.selection.ds_trial_type} "
		+ f"t={cfg.selection.tmin_sec}..{cfg.selection.tmax_sec}"
	)

	# Determinism (best-effort).
	np.random.seed(int(cfg.seed))

	# 1) Load CSVs once.
	csv_paths = sorted({Path(s.csv_path).resolve() for s in cfg.subjects})
	csv_data: dict[Path, tuple[pd.DataFrame, np.ndarray, int]] = {}
	for p in csv_paths:
		df, t_sec_full, n_bins = _read_neuro_csv(Path(p))
		csv_data[Path(p)] = (df, t_sec_full, int(n_bins))

	# Validate time axis + bin count consistency.
	first_t: np.ndarray | None = None
	first_nbins: int | None = None
	for p, (_df, t, nb) in csv_data.items():
		if first_t is None:
			first_t = np.asarray(t, dtype=float)
			first_nbins = int(nb)
		else:
			if int(nb) != int(first_nbins):
				raise ValueError(f"n_bins mismatch across CSVs: {p} has {nb}, expected {first_nbins}")
			if not np.allclose(np.asarray(t, dtype=float), np.asarray(first_t, dtype=float), atol=0.0, rtol=0.0):
				raise ValueError(f"t_sec mismatch across CSVs: {p}")
	assert first_t is not None
	t_sec_full = np.asarray(first_t, dtype=float)

	# 2) Determine global trial set (intersection) after DS + range filtering.
	trial_sets: list[set[int]] = []
	for subj in cfg.subjects:
		df_full, _t, _nb = csv_data[Path(subj.csv_path).resolve()]
		s = _trial_nums_present_for_subject(df_full, rat_id=int(subj.rat_id), selection=cfg.selection)
		trial_sets.append(set(int(x) for x in s.tolist()))
	if not trial_sets:
		raise ValueError("No subjects")
	trial_nums_target = sorted(set.intersection(*trial_sets))
	if len(trial_nums_target) < 2:
		raise ValueError(
			"Global trial intersection too small. "
			+ f"Got {len(trial_nums_target)} trials after filtering; need >=2."
		)
	trial_nums_target_arr = np.asarray(trial_nums_target, dtype=int)
	_log(f"global trial intersection: n_trials={int(trial_nums_target_arr.size)}")

	# 3) Time window slicing indices (shared across all subjects).
	time_idx, t_sec = _time_window_indices(t_sec_full, tmin_sec=cfg.selection.tmin_sec, tmax_sec=cfg.selection.tmax_sec)
	_log(f"time window: T_full={int(t_sec_full.size)} -> T={int(t_sec.size)} | t0={float(t_sec[0]):.3f} t1={float(t_sec[-1]):.3f}")

	# 4) Build each subject block in parallel.
	n_jobs = _resolve_n_jobs(cfg.n_jobs, default_cap=32)
	_log(f"building tensors in parallel (n_jobs={n_jobs})")
	blocks: list[SubjectBlock] = []
	errors: list[str] = []
	with ThreadPoolExecutor(max_workers=int(n_jobs)) as ex:
		futs = []
		for subj in cfg.subjects:
			df_full, _t, _nb = csv_data[Path(subj.csv_path).resolve()]
			futs.append(
				ex.submit(
					_build_subject_block,
					df_full,
					subj,
					cfg.selection,
					trial_nums_target_arr,
					time_idx,
					cfg.bgpfa,
				)
			)
		for fut in as_completed(futs):
			try:
				blocks.append(fut.result())
			except Exception as e:
				errors.append(f"{type(e).__name__}: {e}")
	if errors:
		msg = "\n".join(errors[:10])
		raise RuntimeError(f"Failed building some subject blocks:\n{msg}")
	blocks = sorted(blocks, key=lambda b: b.subject.subject_id)
	if not blocks:
		raise ValueError("No subject blocks built")

	# Sanity: consistent trials/time.
	for b in blocks:
		if not np.array_equal(np.asarray(b.trial_nums, dtype=int), trial_nums_target_arr):
			raise ValueError(f"trial_nums mismatch for {b.subject.subject_id}")
		if not np.array_equal(np.asarray(b.t_sec, dtype=float), np.asarray(t_sec, dtype=float)):
			raise ValueError(f"t_sec mismatch for {b.subject.subject_id}")

	# 5) Concatenate into unified space.
	Y_list = [np.asarray(b.Y_trials, dtype=float) for b in blocks]
	Y_unified = np.concatenate(Y_list, axis=1).astype(float)  # (n_trials, n_cells_total, T)
	n_trials, n_cells_total, T = (int(Y_unified.shape[0]), int(Y_unified.shape[1]), int(Y_unified.shape[2]))
	_log(f"unified tensor: n_trials={n_trials} n_cells_total={n_cells_total} T={T}")
	if n_cells_total < 1:
		raise ValueError("No cells in unified tensor")

	# 6) Sigma vector for unified tensor.
	sigma_cells_init = _sigma_cells_for_unified(blocks, sigma_scope=str(cfg.sigma_scope), sigma_agg=str(cfg.bgpfa.sigma_agg))
	sigma_cells_init = np.maximum(np.asarray(sigma_cells_init, dtype=float) * float(cfg.bgpfa.sigma_scale), 1e-3)
	if int(sigma_cells_init.size) != int(n_cells_total):
		raise ValueError("sigma_cells_init size mismatch")

	# 7) Fit bGPFA on unified tensor.
	group_label = _infer_group_label(blocks)
	trial_part = f"trials{int(cfg.selection.trial_min)}-{int(cfg.selection.trial_max)}_{cfg.selection.ds_trial_type}"
	out_stem = f"unified_{group_label}_{trial_part}_bgpfa"
	ckpt_path = run_paths.checkpoints_dir / f"{out_stem}_ckpt_export.pt"

	# Checkpoint metadata (rats / cohorts / labels) embedded in the exported model file.
	ckpt_extra = _checkpoint_metadata_from_blocks(blocks, cfg=cfg)

	fit = fit_bgpfa_unified(
		Y_trials=Y_unified,
		t_sec=t_sec,
		trial_nums=trial_nums_target_arr,
		sigma_cells=sigma_cells_init,
		cfg=cfg.bgpfa,
		log_path=logs_path,
		log_prefix=out_stem,
		checkpoint_export_path=ckpt_path,
		checkpoint_extra=ckpt_extra,
	)

	# 8) Export outputs.
	export_unified_outputs(
		out_dir=run_paths.run_dir,
		out_stem=out_stem,
		cfg=cfg,
		blocks=blocks,
		fit=fit,
	)


# ============================================================
# Fit + export
# ============================================================


def fit_bgpfa_unified(
	*,
	Y_trials: np.ndarray,
	t_sec: np.ndarray,
	trial_nums: np.ndarray,
	sigma_cells: np.ndarray,
	cfg: BgpfaConfig,
	log_path: Path,
	log_prefix: str,
	checkpoint_export_path: Path,
	checkpoint_extra: dict[str, object] | None = None,
) -> UnifiedFitResult:
	"""Fit bGPFA (mgplvm) and export the final checkpoint."""

	if Y_trials.ndim != 3:
		raise ValueError("Y_trials must be (n_trials,n_cells,T)")
	n_trials, n_cells, T = (int(Y_trials.shape[0]), int(Y_trials.shape[1]), int(Y_trials.shape[2]))
	if n_trials < 2:
		raise ValueError("Need >=2 trials")
	if int(np.asarray(t_sec).size) != int(T):
		raise ValueError("t_sec must match T")

	# Clamp d_fit to n_cells.
	d_fit_req = int(cfg.d_fit)
	d_fit_eff = int(max(1, min(int(d_fit_req), int(n_cells))))
	if d_fit_eff != d_fit_req:
		print(f"note: clamping d_fit {d_fit_req} -> {d_fit_eff} (n_cells={n_cells})")

	imp = _bgpfa_import()
	if imp is None:
		raise RuntimeError("Failed to import mgplvm/torch")
	torch, mgp = imp
	device = mgp.utils.get_device()

	# Torch tensors.
	data = torch.tensor(np.asarray(Y_trials, dtype=float), dtype=torch.get_default_dtype()).to(device)
	fit_ts = torch.tensor(np.arange(T), dtype=torch.get_default_dtype())[None, None, :].to(device)

	# Likelihood: Gaussian, per-neuron sigma.
	sig = torch.tensor(np.asarray(sigma_cells, dtype=float), dtype=torch.get_default_dtype())
	lik = mgp.likelihoods.Gaussian(
		n_cells,
		sigma=sig,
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

	log_path = Path(log_path)
	log_prefix = str(log_prefix).strip()
	print_every = int(max(1, int(cfg.print_every)))
	max_steps = int(max(1, int(cfg.max_steps)))

	def _log_line(msg: str) -> None:
		text = f"{log_prefix}\t{msg}" if log_prefix else msg
		with open(log_path, "a", encoding="utf-8") as f:
			f.write(text + "\n")

	t0 = time.time()

	def cb(mod_cb, i: int, loss_val) -> bool:
		step = int(i) + 1
		if (step % int(print_every) != 0) and (step not in {1, int(max_steps)}):
			return False
		try:
			dim_scales = mod_cb.obs.dim_scale.detach().cpu().numpy().flatten().astype(float)
			log_sd = np.log(np.maximum(dim_scales, 1e-12))
			top = np.sort(log_sd)[::-1][: min(6, int(log_sd.size))]
			# Use posterior mean magnitude as the latent mean scale diagnostic.
			lat_mu = mod_cb.lat_dist.lat_mu.detach().cpu().numpy().astype(float)
			nus = np.sqrt(np.mean(lat_mu**2, axis=(0, 1)))
			top_nu = np.sort(nus)[::-1][: min(6, int(nus.size))]
			msg = (
				f"step={step} elapsed_s={time.time()-t0:.1f} loss={float(loss_val):.6g} "
				+ f"top_log_sd={np.round(top,2).tolist()} top_nu={np.round(top_nu,3).tolist()}"
			)
		except Exception as e:
			msg = f"step={step} elapsed_s={time.time()-t0:.1f} loss={float(loss_val):.6g} note={type(e).__name__}:{e}"
		print(msg)
		_log_line(msg)
		return False

	train_ps = mgp.crossval.training_params(
		max_steps=int(max_steps),
		n_mc=int(cfg.n_mc),
		lrate=float(cfg.lrate),
		callback=cb,
		print_every=np.nan,
	)
	_ = mgp.crossval.train_model(mod, data, train_ps)

	# Final export (max_steps).
	export_state = {k: v.detach().cpu() if hasattr(v, "detach") else v for (k, v) in mod.state_dict().items()}
	checkpoint_export_path = Path(checkpoint_export_path)
	checkpoint_export_path.parent.mkdir(parents=True, exist_ok=True)

	dim_scales = mod.obs.dim_scale.detach().cpu().numpy().flatten().astype(float)
	order = np.argsort(-dim_scales)
	lat_mu = mod.lat_dist.lat_mu.detach().cpu().numpy().astype(float)

	model_info: dict[str, object] = {
		"device": str(device),
		"n_trials": int(n_trials),
		"n_cells": int(n_cells),
		"T": int(T),
		"d_fit": int(d_fit_eff),
		"d_fit_requested": int(d_fit_req),
		"ell0_bins": float(cfg.ell0_bins),
		"rho": float(cfg.rho),
		"ard": bool(cfg.ard),
		"learn_sigma": bool(cfg.learn_sigma),
		"max_steps": int(max_steps),
		"n_mc": int(cfg.n_mc),
		"lrate": float(cfg.lrate),
		"checkpoint_export_path": str(checkpoint_export_path),
	}

	payload: dict[str, object] = {
		"state_dict": export_state,
		"model_info": model_info,
		"trial_nums": np.asarray(trial_nums, dtype=int),
		"t_sec": np.asarray(t_sec, dtype=float),
		"sigma_cells_init": np.asarray(sigma_cells, dtype=float),
		"dim_scales": np.asarray(dim_scales, dtype=float),
		"order": np.asarray(order, dtype=int),
	}
	if checkpoint_extra:
		for k, v in checkpoint_extra.items():
			kk = str(k)
			if kk in payload:
				kk = f"extra_{kk}"
			payload[kk] = v
	torch.save(payload, checkpoint_export_path)
	print("saved:", checkpoint_export_path)
	_log_line(f"saved_ckpt\t{checkpoint_export_path}")

	return UnifiedFitResult(
		lat_mu=np.asarray(lat_mu, dtype=float),
		order=np.asarray(order, dtype=int),
		dim_scales=np.asarray(dim_scales, dtype=float),
		t_sec=np.asarray(t_sec, dtype=float),
		trial_nums=np.asarray(trial_nums, dtype=int),
		sigma_cells_init=np.asarray(sigma_cells, dtype=float),
		model_info=model_info,
		checkpoint_export_path=str(checkpoint_export_path),
	)


def export_unified_outputs(*, out_dir: Path, out_stem: str, cfg: UnifiedRunConfig, blocks: list[SubjectBlock], fit: UnifiedFitResult) -> None:
	out_dir = Path(out_dir)
	out_dir.mkdir(parents=True, exist_ok=True)

	# Cell mapping arrays.
	subjects = [b.subject for b in blocks]
	subject_ids = np.asarray([s.subject_id for s in subjects], dtype=str)
	subject_rat_ids = np.asarray([int(s.rat_id) for s in subjects], dtype=int)
	subject_groups = np.asarray([str(s.group) for s in subjects], dtype=str)
	subject_csvs = np.asarray([str(s.csv_path) for s in subjects], dtype=str)

	cell_subject_idx: list[int] = []
	cell_rat_id: list[int] = []
	cell_local_id: list[int] = []
	for si, b in enumerate(blocks):
		n_cells = int(b.Y_trials.shape[1])
		cell_subject_idx.extend([int(si)] * n_cells)
		cell_rat_id.extend([int(b.subject.rat_id)] * n_cells)
		cell_local_id.extend([int(x) for x in np.asarray(b.cell_ids, dtype=int).tolist()])
	cell_subject_idx_arr = np.asarray(cell_subject_idx, dtype=int)
	cell_rat_id_arr = np.asarray(cell_rat_id, dtype=int)
	cell_local_id_arr = np.asarray(cell_local_id, dtype=int)

	# Trial-level labels per subject.
	behavior_by_subject = np.stack([np.asarray(b.behavior, dtype=int) for b in blocks], axis=0)
	press_mask_by_subject = np.stack([np.asarray(b.press_mask, dtype=bool) for b in blocks], axis=0)
	trial_type_by_subject = np.stack([np.asarray(b.trial_type, dtype=int) for b in blocks], axis=0)

	# 1) Latents NPZ.
	npz_path = out_dir / f"{out_stem}_latents.npz"
	payload: dict[str, object] = {
		"lat_mu": np.asarray(fit.lat_mu, dtype=float),
		"order": np.asarray(fit.order, dtype=int),
		"dim_scales": np.asarray(fit.dim_scales, dtype=float),
		"t_sec": np.asarray(fit.t_sec, dtype=float),
		"trial_nums": np.asarray(fit.trial_nums, dtype=int),
		"sigma_cells_init": np.asarray(fit.sigma_cells_init, dtype=float),
		"sigma_scope": np.asarray(str(cfg.sigma_scope), dtype=str),
		"learn_sigma": np.asarray(bool(cfg.bgpfa.learn_sigma)),
		"selection_trial_min": np.asarray(int(cfg.selection.trial_min)),
		"selection_trial_max": np.asarray(int(cfg.selection.trial_max)),
		"selection_ds_trial_type": np.asarray(str(cfg.selection.ds_trial_type), dtype=str),
		"selection_tmin_sec": (np.asarray(float(cfg.selection.tmin_sec)) if cfg.selection.tmin_sec is not None else None),
		"selection_tmax_sec": (np.asarray(float(cfg.selection.tmax_sec)) if cfg.selection.tmax_sec is not None else None),
		"subjects": subject_ids,
		"subject_rat_ids": subject_rat_ids,
		"subject_groups": subject_groups,
		"subject_csvs": subject_csvs,
		"cell_subject_idx": cell_subject_idx_arr,
		"cell_rat_id": cell_rat_id_arr,
		"cell_local_id": cell_local_id_arr,
		"behavior_by_subject": behavior_by_subject,
		"press_mask_by_subject": press_mask_by_subject,
		"trial_type_by_subject": trial_type_by_subject,
		"model_info_json": np.asarray(json.dumps(fit.model_info, sort_keys=True), dtype=str),
		"config_json": np.asarray(json.dumps(_jsonable(asdict(cfg)), sort_keys=True), dtype=str),
	}
	payload = {k: v for (k, v) in payload.items() if v is not None}
	np.savez_compressed(npz_path, **payload)
	print("saved:", npz_path)

	# 2) Diagnostic plot: log(s_d) vs latent mean scale.
	plot_path = out_dir / f"{out_stem}_dim_scales_vs_latent_mean.png"
	_plot_dim_scale_vs_latent_mean_scale(
		lat_mu=np.asarray(fit.lat_mu, dtype=float),
		dim_scales=np.asarray(fit.dim_scales, dtype=float),
		out_path=plot_path,
		title=str(out_stem),
	)

	# 3) Write a human-readable metadata JSON for convenience.
	meta_path = out_dir / f"{out_stem}_export_metadata.json"
	meta = {
		"out_stem": str(out_stem),
		"subjects": [asdict(s) for s in subjects],
		"selection": asdict(cfg.selection),
		"bgpfa": asdict(cfg.bgpfa),
		"sigma_scope": str(cfg.sigma_scope),
		"fit": {"checkpoint_export_path": fit.checkpoint_export_path, "model_info": fit.model_info},
	}
	_write_text(meta_path, json.dumps(_jsonable(meta), indent=2, sort_keys=True))
	print("saved:", meta_path)


# ============================================================
# Tensor construction (per subject)
# ============================================================


def _trial_nums_present_for_subject(df_full: pd.DataFrame, *, rat_id: int, selection: TrialSelection) -> np.ndarray:
	"""Return sorted unique trial_nums for this rat after DS+/- and range filtering."""
	df = df_full.loc[df_full["rat_id"].astype(int) == int(rat_id)].copy()
	if df.empty:
		return np.zeros((0,), dtype=int)
	df = _filter_by_ds_trial_type(df, str(selection.ds_trial_type))
	if df.empty:
		return np.zeros((0,), dtype=int)
	lo, hi = int(selection.trial_min), int(selection.trial_max)
	use_mask = (df["trial_num"].astype(int) >= lo) & (df["trial_num"].astype(int) <= hi)
	trial_nums = sorted({int(x) for x in df.loc[use_mask, "trial_num"].astype(int).unique().tolist()})
	return np.asarray(trial_nums, dtype=int)


def _build_subject_block(
	df_full: pd.DataFrame,
	subj: SubjectSpec,
	selection: TrialSelection,
	trial_nums_target: np.ndarray,
	time_idx: np.ndarray,
	bg_cfg: BgpfaConfig,
) -> SubjectBlock:
	"""Build (n_trials,n_cells,T) tensor for one subject and estimate sigma per neuron."""
	df = df_full.loc[df_full["rat_id"].astype(int) == int(subj.rat_id)].copy()
	if df.empty:
		raise ValueError(f"{subj.subject_id}: no rows for rat_id={subj.rat_id}")
	df = _filter_by_ds_trial_type(df, str(selection.ds_trial_type))
	if df.empty:
		raise ValueError(f"{subj.subject_id}: empty after DS filter")

	# Assign cell ids by trial reset semantics (within rat).
	df = _assign_cell_ids_by_trial_resets(df)

	# Time axis from bins.
	bin_cols = [c for c in df.columns if c.startswith("bin_")]
	if not bin_cols:
		raise ValueError(f"{subj.subject_id}: no bin_ columns")
	n_bins = int(len(bin_cols))
	t_sec_full = TIME_START_SEC + (np.arange(n_bins, dtype=float) * (float(BIN_MS) / 1000.0))
	t_sec = np.asarray(t_sec_full, dtype=float)[np.asarray(time_idx, dtype=int)]

	# Validate target trials exist at all (trial_nums_target already intersection, but keep a guard).
	if int(trial_nums_target.size) < 2:
		raise ValueError("trial_nums_target too small")

	cell_ids = sorted({int(x) for x in df["cell_id"].astype(int).unique().tolist()})
	if not cell_ids:
		raise ValueError(f"{subj.subject_id}: no cells")

	cells_ok: list[int] = []
	Y_cells: list[np.ndarray] = []
	first_behavior: np.ndarray | None = None
	first_trial_type: np.ndarray | None = None
	behavior_raw: np.ndarray | None = None
	trial_type_raw: np.ndarray | None = None

	for cid in cell_ids:
		g = df.loc[df["cell_id"].astype(int) == int(cid)].copy()
		g = g.sort_values("trial_num")
		g = g.set_index(g["trial_num"].astype(int), drop=False)
		if not np.all(np.isin(np.asarray(trial_nums_target, dtype=int), g.index.values.astype(int))):
			continue
		Y_ct = g.loc[trial_nums_target, bin_cols].to_numpy(dtype=float)  # (n_trials, T_full)
		b = g.loc[trial_nums_target, "behavior"].to_numpy(dtype=int)
		tt = g.loc[trial_nums_target, "trial_type"].to_numpy(dtype=int)
		if first_behavior is None:
			first_behavior = b
			first_trial_type = tt
			behavior_raw = b.copy()
			trial_type_raw = tt.copy()
		else:
			if not np.array_equal(b, first_behavior):
				raise ValueError(f"{subj.subject_id}: behavior labels differ across cells")
			if not np.array_equal(tt, first_trial_type):
				raise ValueError(f"{subj.subject_id}: trial_type labels differ across cells")
		# Slice time window.
		Y_ct = np.asarray(Y_ct, dtype=float)[:, np.asarray(time_idx, dtype=int)]
		Y_cells.append(Y_ct)
		cells_ok.append(int(cid))

	if not cells_ok:
		raise ValueError(f"{subj.subject_id}: no complete cells for target trials (n_trials={int(trial_nums_target.size)})")

	# Stack into (n_trials, n_cells, T)
	Y_trials = np.stack(Y_cells, axis=1).astype(float)
	behavior = np.asarray(behavior_raw, dtype=int).ravel()
	press_mask = (behavior == 1)
	trial_type = np.asarray(trial_type_raw, dtype=int).ravel()

	# Estimate per-neuron sigma as weighted average of within-class SDs.
	sigma_cells, _sigma_t, sigma_mode = _estimate_sigma_weighted_sd(
		Y_trials,
		press_mask=press_mask,
		sigma_agg=str(bg_cfg.sigma_agg),
	)
	sigma_cells = np.maximum(np.asarray(sigma_cells, dtype=float), 1e-6)

	return SubjectBlock(
		subject=subj,
		Y_trials=np.asarray(Y_trials, dtype=float),
		t_sec=np.asarray(t_sec, dtype=float),
		trial_nums=np.asarray(trial_nums_target, dtype=int),
		behavior=np.asarray(behavior, dtype=int),
		press_mask=np.asarray(press_mask, dtype=bool),
		trial_type=np.asarray(trial_type, dtype=int),
		cell_ids=np.asarray(cells_ok, dtype=int),
		sigma_cells_per_neuron=np.asarray(sigma_cells, dtype=float),
		sigma_mode=str(sigma_mode),
	)


# ============================================================
# Sigma helpers
# ============================================================


def _estimate_sigma_weighted_sd(
	Y_trials: np.ndarray,
	*,
	press_mask: np.ndarray | None,
	sigma_agg: str,
) -> tuple[np.ndarray, np.ndarray, str]:
	"""Per-neuron sigma using a weighted average of press/no-press SD.

	This matches the user-requested rule:
	  sigma = w1 * sd_press + w0 * sd_nopress
	computed independently per neuron (and per time bin), then aggregated over time.
	"""
	Y = np.asarray(Y_trials, dtype=float)
	if Y.ndim != 3 or int(Y.shape[0]) < 2:
		raise ValueError("Y_trials must be (n_trials,n_cells,T) with n_trials>=2")
	# Base estimator.
	sigma_t_all = np.std(Y, axis=0, ddof=0)  # (n_cells,T)
	sigma_t = sigma_t_all
	mode = "all_trials"
	if press_mask is not None and int(np.asarray(press_mask).size) == int(Y.shape[0]):
		pm = np.asarray(press_mask, dtype=bool).ravel()
		n1 = int(np.sum(pm))
		n0 = int(np.sum(~pm))
		if n1 >= 2 and n0 >= 2:
			Y1 = Y[pm, :, :]
			Y0 = Y[~pm, :, :]
			sd1 = np.std(Y1, axis=0, ddof=0)
			sd0 = np.std(Y0, axis=0, ddof=0)
			w1 = float(n1) / float(n1 + n0)
			w0 = float(n0) / float(n1 + n0)
			sigma_t = (w1 * sd1) + (w0 * sd0)
			mode = "within_behavior_weighted_sd"

	agg = str(sigma_agg).strip().lower()
	if agg == "mean":
		sigma_cells = np.mean(sigma_t, axis=1)
	else:
		sigma_cells = np.sqrt(np.mean(np.square(sigma_t), axis=1))
	return sigma_cells.astype(float), sigma_t.astype(float), str(mode)


def _sigma_cells_for_unified(blocks: list[SubjectBlock], *, sigma_scope: str, sigma_agg: str) -> np.ndarray:
	scope = str(sigma_scope).strip().lower()
	if scope in {"per-neuron", "per_neuron", "neuron"}:
		return np.concatenate([np.asarray(b.sigma_cells_per_neuron, dtype=float) for b in blocks], axis=0)
	if scope in {"per-rat", "per_rat", "rat"}:
		sig_all: list[np.ndarray] = []
		for b in blocks:
			Y = np.asarray(b.Y_trials, dtype=float)
			pm = np.asarray(b.press_mask, dtype=bool).ravel()
			n_trials = int(Y.shape[0])
			n_cells = int(Y.shape[1])
			if int(pm.size) != int(n_trials):
				pm = np.zeros((int(n_trials),), dtype=bool)
			n1 = int(np.sum(pm))
			n0 = int(np.sum(~pm))

			def _agg_time(sig_t: np.ndarray) -> np.ndarray:
				agg = str(sigma_agg).strip().lower()
				if agg == "mean":
					return np.mean(sig_t, axis=1)
				return np.sqrt(np.mean(np.square(sig_t), axis=1))

			sigma_t_all = np.std(Y, axis=0, ddof=0)
			sigma_cells_all = _agg_time(np.asarray(sigma_t_all, dtype=float))
			s_all = float(np.mean(sigma_cells_all))
			s_rat = s_all
			mode = "all_trials"
			if n1 >= 2 and n0 >= 2:
				sigma_t1 = np.std(Y[pm, :, :], axis=0, ddof=0)
				sigma_t0 = np.std(Y[~pm, :, :], axis=0, ddof=0)
				s1 = float(np.mean(_agg_time(np.asarray(sigma_t1, dtype=float))))
				s0 = float(np.mean(_agg_time(np.asarray(sigma_t0, dtype=float))))
				w1 = float(n1) / float(n1 + n0)
				w0 = float(n0) / float(n1 + n0)
				s_rat = float((w1 * s1) + (w0 * s0))
				mode = "within_behavior_weighted_sd"
			s_rat = float(max(s_rat, 1e-6))
			sig_all.append(np.full((int(n_cells),), s_rat, dtype=float))
		return np.concatenate(sig_all, axis=0)
	raise ValueError(f"Unknown sigma_scope={sigma_scope!r} (expected per-neuron|per-rat)")


# ============================================================
# Plotting
# ============================================================


def _plot_dim_scale_vs_latent_mean_scale(*, lat_mu: np.ndarray, dim_scales: np.ndarray, out_path: Path, title: str) -> None:
	"""Plot log(ARD scale) vs latent mean scale.

	This mirrors the MIT bGPFA example notebook diagnostic, using posterior mean
	latents that we export.
	"""
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)
	X = np.asarray(lat_mu, dtype=float)
	if X.ndim != 3:
		raise ValueError("lat_mu must be (n_trials,T,d_fit)")
	nus = np.sqrt(np.nanmean(X**2, axis=(0, 1)))
	sd = np.asarray(dim_scales, dtype=float).ravel()
	if int(sd.size) != int(nus.size):
		sd = np.full((int(nus.size),), np.nan, dtype=float)
	log_sd = np.log(np.maximum(sd, 1e-12))

	fig, ax = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
	if int(nus.size) > 0:
		ax.scatter(log_sd, nus, c="k", marker="x", s=80, linewidths=1.8)
		ax.set_xlabel("log s_d")
		ax.set_ylabel("latent mean scale (RMS)")
		ax.set_title(str(title))
		ax.grid(True, alpha=0.25)
	else:
		ax.set_title(str(title) + " (no dims)")
		ax.set_axis_off()
	fig.savefig(out_path, dpi=220)
	plt.close(fig)
	print("saved:", out_path)


# ============================================================
# CLI + paths + CSV helpers
# ============================================================


def _parse_optional_float(s: str) -> float | None:
	s = str(s).strip()
	if s == "" or s.lower() in {"none", "null", "nan"}:
		return None
	return float(s)


def _parse_int_list(s: str | None) -> list[int] | None:
	if s is None:
		return None
	txt = str(s).strip()
	if not txt:
		return None
	parts = [p.strip() for p in txt.replace(";", ",").split(",") if p.strip()]
	out: list[int] = []
	for p in parts:
		out.append(int(p))
	return out if out else None


def _build_config_from_cli(argv: list[str] | None = None) -> UnifiedRunConfig:
	parser = argparse.ArgumentParser(description="Unified multi-rat bGPFA")
	parser.add_argument("csv", nargs="*", help="Headerless neural CSV path(s)")
	parser.add_argument("--csv-root", default=None, help="Optional root for relative CSV paths")
	parser.add_argument("--runs-dir", default=None, help="Root directory for run outputs (default: magnolia-hpc/runs)")
	parser.add_argument("--run-id", default=None, help="Run identifier (default: $SLURM_JOB_ID or timestamp)")
	parser.add_argument("--group", default="all", choices=["con", "str", "all"], help="Combine rats from con/str/all")
	parser.add_argument("--rat-ids", default=None, help="Optional comma-separated rat ids to include (e.g. 1,2,3)")
	parser.add_argument("--trial-min", type=int, default=int(DEFAULT_TRIAL_MIN))
	parser.add_argument("--trial-max", type=int, default=int(DEFAULT_TRIAL_MAX))
	parser.add_argument("--ds-trial-type", default=str(DEFAULT_DS_TRIAL_TYPE), choices=["plus", "minus", "both"])
	parser.add_argument("--tmin", type=_parse_optional_float, default=DEFAULT_TMIN_SEC)
	parser.add_argument("--tmax", type=_parse_optional_float, default=DEFAULT_TMAX_SEC)

	parser.add_argument("--sigma-scope", default="per-neuron", choices=["per-neuron", "per-rat"], help="Sigma per neuron or shared per rat")
	parser.add_argument("--sigma-agg", default=str(BgpfaConfig().sigma_agg), choices=["rms", "mean"], help="Aggregate sigma(t) over time")
	parser.add_argument("--sigma-scale", type=float, default=float(BgpfaConfig().sigma_scale))

	parser.add_argument("--d-fit", type=int, default=int(BgpfaConfig().d_fit))
	parser.add_argument("--ell0-bins", type=float, default=float(BgpfaConfig().ell0_bins))
	parser.add_argument("--rho", type=float, default=float(BgpfaConfig().rho))
	parser.add_argument("--max-steps", type=int, default=int(BgpfaConfig().max_steps))
	parser.add_argument("--n-mc", type=int, default=int(BgpfaConfig().n_mc))
	parser.add_argument("--lrate", type=float, default=float(BgpfaConfig().lrate))
	parser.add_argument("--ard", action=argparse.BooleanOptionalAction, default=bool(BgpfaConfig().ard))
	parser.add_argument("--learn-sigma", action=argparse.BooleanOptionalAction, default=bool(BgpfaConfig().learn_sigma))
	parser.add_argument("--print-every", type=int, default=int(BgpfaConfig().print_every))
	parser.add_argument("--n-jobs", type=int, default=None, help="Thread workers for tensor construction")
	parser.add_argument("--seed", type=int, default=0)

	args = parser.parse_args(argv)
	csv_root = Path(args.csv_root).expanduser().resolve() if args.csv_root else None

	csv_args = list(args.csv) if args.csv else list(DEFAULT_CSV_PATHS)
	if not csv_args:
		raise ValueError("No CSV paths provided")

	# Resolve and filter CSVs by group.
	group = str(args.group).strip().lower()
	csv_paths: list[Path] = []
	for p in csv_args:
		pp = _resolve_input_path(p, csv_root=csv_root)
		if not pp.exists():
			raise FileNotFoundError(f"CSV not found: {pp}")
		name = str(pp.name).lower()
		if group == "con" and ("_con_" not in name and "control" not in name and "con" not in name):
			continue
		if group == "str" and ("_str_" not in name and "stress" not in name and "str" not in name):
			continue
		csv_paths.append(pp)
	if not csv_paths:
		raise ValueError(f"No CSVs selected for group={group!r}")

	rat_ids_filter = _parse_int_list(args.rat_ids)

	# Build subject list: every rat in each selected CSV.
	subjects: list[SubjectSpec] = []
	for pp in csv_paths:
		cohort = _cohort_from_csv_name(str(pp.name))
		rats = _list_rat_ids_in_csv(pp)
		if rat_ids_filter is not None:
			rats = [r for r in rats if int(r) in set(int(x) for x in rat_ids_filter)]
		for rid in rats:
			stem = Path(pp).stem
			subj_id = f"{stem}_rat{int(rid)}"
			subjects.append(SubjectSpec(csv_path=pp, rat_id=int(rid), group=str(cohort), subject_id=str(subj_id)))
	if not subjects:
		raise ValueError("No subjects found after filtering")

	selection = TrialSelection(
		trial_min=int(args.trial_min),
		trial_max=int(args.trial_max),
		ds_trial_type=str(args.ds_trial_type).lower(),
		tmin_sec=args.tmin,
		tmax_sec=args.tmax,
	)
	if int(selection.trial_max) < int(selection.trial_min):
		raise ValueError("trial_max must be >= trial_min")

	bgpfa = BgpfaConfig(
		d_fit=int(args.d_fit),
		ell0_bins=float(args.ell0_bins),
		rho=float(args.rho),
		max_steps=int(args.max_steps),
		n_mc=int(args.n_mc),
		lrate=float(args.lrate),
		ard=bool(args.ard),
		learn_sigma=bool(args.learn_sigma),
		sigma_scale=float(args.sigma_scale),
		sigma_agg=str(args.sigma_agg),
		print_every=int(args.print_every),
	)
	return UnifiedRunConfig(
		selection=selection,
		bgpfa=bgpfa,
		subjects=subjects,
		sigma_scope=str(args.sigma_scope),
		runs_dir=(str(args.runs_dir) if args.runs_dir is not None else None),
		run_id=(str(args.run_id) if args.run_id is not None else None),
		n_jobs=(int(args.n_jobs) if args.n_jobs is not None else None),
		seed=int(args.seed),
	)


def _default_run_id() -> str:
	slurm_job_id = os.environ.get("SLURM_JOB_ID")
	if slurm_job_id:
		return str(slurm_job_id)
	return time.strftime("%Y%m%d_%H%M%S")


def _ensure_dir(p: Path) -> Path:
	p = Path(p)
	p.mkdir(parents=True, exist_ok=True)
	return p


def _write_text(path: Path, text: str) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with open(path, "w", encoding="utf-8") as f:
		f.write(text)


def _jsonable(x: object) -> object:
	if isinstance(x, Path):
		return str(x)
	if isinstance(x, dict):
		return {str(k): _jsonable(v) for k, v in x.items()}
	if isinstance(x, (list, tuple)):
		return [_jsonable(v) for v in x]
	return x


def _write_run_metadata(*, run_dir: Path, run_id: str, cfg: UnifiedRunConfig, argv: list[str]) -> None:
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


def _resolve_run_paths(*, runs_dir_arg: str | None, run_id_arg: str | None) -> RunPaths:
	base_dir = Path(__file__).resolve().parent
	runs_dir = Path(runs_dir_arg).expanduser().resolve() if runs_dir_arg else (base_dir / DEFAULT_RUNS_DIRNAME)
	run_id = str(run_id_arg).strip() if run_id_arg else _default_run_id()
	if not run_id:
		run_id = _default_run_id()
	run_dir = _ensure_dir(Path(runs_dir) / run_id)
	checkpoints_dir = _ensure_dir(run_dir / "checkpoints")
	logs_path = run_dir / "unifiedBgpfalogs.txt"
	return RunPaths(
		runs_dir=Path(runs_dir),
		run_id=str(run_id),
		run_dir=Path(run_dir),
		checkpoints_dir=Path(checkpoints_dir),
		logs_path=Path(logs_path),
	)


def _resolve_input_path(p: str | Path, *, csv_root: Path | None) -> Path:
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
	df0 = pd.read_csv(Path(csv_path), header=None, usecols=[0], names=["rat_id"], low_memory=False)
	rats = sorted({int(x) for x in df0["rat_id"].astype(int).unique().tolist()})
	return [int(r) for r in rats]


def _read_neuro_csv(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray, int]:
	csv_path = Path(csv_path)
	if not csv_path.exists():
		raise FileNotFoundError(str(csv_path))
	df0 = pd.read_csv(csv_path, header=None, low_memory=False)
	if int(df0.shape[1]) <= int(CSV_N_META_COLS):
		raise ValueError("CSV has too few columns")
	n_bins = int(df0.shape[1]) - int(CSV_N_META_COLS)
	cols = ["rat_id", "unit_id", "trial_num", "trial_type", "behavior"] + [f"bin_{i+1}" for i in range(n_bins)]
	df0.columns = cols
	for c in ["rat_id", "unit_id", "trial_num", "trial_type", "behavior"]:
		df0[c] = pd.to_numeric(df0[c], errors="raise").astype(int)
	for c in [c for c in cols if c.startswith("bin_")]:
		df0[c] = pd.to_numeric(df0[c], errors="raise").astype(float)
	t_sec = TIME_START_SEC + (np.arange(n_bins, dtype=float) * (float(BIN_MS) / 1000.0))
	return df0, t_sec.astype(float), int(n_bins)


def _assign_cell_ids_by_trial_resets(df: pd.DataFrame) -> pd.DataFrame:
	df = df.sort_index().copy()
	trial_num = df["trial_num"].astype(int).to_numpy()
	resets = np.zeros_like(trial_num, dtype=bool)
	resets[1:] = trial_num[1:] < trial_num[:-1]
	cell_id = np.cumsum(resets).astype(int)
	df["cell_id"] = cell_id
	return df


def _filter_by_ds_trial_type(df: pd.DataFrame, mode: str) -> pd.DataFrame:
	m = str(mode).strip().lower()
	if m in {"plus", "ds+", "+", "1"}:
		return df.loc[df["trial_type"].astype(int) == 1].copy()
	if m in {"minus", "ds-", "-", "0"}:
		return df.loc[df["trial_type"].astype(int) == 0].copy()
	if m in {"both", "all", "either"}:
		return df.copy()
	raise ValueError(f"Unknown ds_trial_type={mode!r}")


def _time_window_indices(t_sec: np.ndarray, *, tmin_sec: float | None, tmax_sec: float | None) -> tuple[np.ndarray, np.ndarray]:
	t = np.asarray(t_sec, dtype=float).ravel()
	mask = np.ones((int(t.size),), dtype=bool)
	if tmin_sec is not None:
		mask &= t >= float(tmin_sec)
	if tmax_sec is not None:
		mask &= t <= float(tmax_sec)
	idx = np.flatnonzero(mask)
	if int(idx.size) < 2:
		raise ValueError("Time window too small")
	return np.asarray(idx, dtype=int), np.asarray(t[idx], dtype=float)


def _resolve_n_jobs(n_jobs: int | None, *, default_cap: int) -> int:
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


def _infer_group_label(blocks: list[SubjectBlock]) -> str:
	# Primary: return cohort label if homogeneous; otherwise treat as "all".
	cohorts = sorted({str(b.subject.group).strip().lower() for b in blocks})
	cohorts = [c for c in cohorts if c]
	if len(cohorts) == 1 and cohorts[0] in {"con", "str"}:
		return cohorts[0]
	if len(cohorts) >= 2 and set(cohorts).issubset({"con", "str"}):
		return "all"
	# Fallback: if all from one csv, use that stem, else "multi".
	stems = sorted({Path(b.subject.csv_path).stem for b in blocks})
	if len(stems) == 1:
		return stems[0]
	return "multi"


def _cohort_from_csv_name(name: str) -> str:
	"""Infer cohort from CSV filename (best-effort)."""
	n = str(name).lower()
	if "_con_" in n or "control" in n or n.startswith("con") or "_con" in n:
		return "con"
	if "_str_" in n or "stress" in n or n.startswith("str") or "_str" in n:
		return "str"
	return "unknown"


def _checkpoint_metadata_from_blocks(blocks: list[SubjectBlock], *, cfg: UnifiedRunConfig) -> dict[str, object]:
	"""Metadata embedded into the exported checkpoint file."""
	subjects = [b.subject for b in blocks]
	subject_ids = [str(s.subject_id) for s in subjects]
	subject_rat_ids = [int(s.rat_id) for s in subjects]
	subject_groups = [str(s.group) for s in subjects]
	subject_csvs = [str(s.csv_path) for s in subjects]

	# Cell mapping arrays.
	cell_subject_idx: list[int] = []
	cell_rat_id: list[int] = []
	cell_local_id: list[int] = []
	for si, b in enumerate(blocks):
		n_cells = int(b.Y_trials.shape[1])
		cell_subject_idx.extend([int(si)] * n_cells)
		cell_rat_id.extend([int(b.subject.rat_id)] * n_cells)
		cell_local_id.extend([int(x) for x in np.asarray(b.cell_ids, dtype=int).tolist()])

	behavior_by_subject = np.stack([np.asarray(b.behavior, dtype=int) for b in blocks], axis=0)
	press_mask_by_subject = np.stack([np.asarray(b.press_mask, dtype=bool) for b in blocks], axis=0)
	trial_type_by_subject = np.stack([np.asarray(b.trial_type, dtype=int) for b in blocks], axis=0)

	return {
		"subjects": subject_ids,
		"subject_rat_ids": np.asarray(subject_rat_ids, dtype=int),
		"subject_groups": np.asarray(subject_groups, dtype=str),
		"subject_csvs": np.asarray(subject_csvs, dtype=str),
		"cell_subject_idx": np.asarray(cell_subject_idx, dtype=int),
		"cell_rat_id": np.asarray(cell_rat_id, dtype=int),
		"cell_local_id": np.asarray(cell_local_id, dtype=int),
		"behavior_by_subject": np.asarray(behavior_by_subject, dtype=int),
		"press_mask_by_subject": np.asarray(press_mask_by_subject, dtype=bool),
		"trial_type_by_subject": np.asarray(trial_type_by_subject, dtype=int),
		"selection": _jsonable(asdict(cfg.selection)),
		"bgpfa_cfg": _jsonable(asdict(cfg.bgpfa)),
		"sigma_scope": str(cfg.sigma_scope),
	}


def _bgpfa_import():
	try:
		import torch  # type: ignore
		import mgplvm as mgp  # type: ignore

		try:
			torch.backends.cuda.matmul.allow_tf32 = True
			torch.backends.cudnn.allow_tf32 = True
			if hasattr(torch, "set_float32_matmul_precision"):
				torch.set_float32_matmul_precision("high")
		except Exception:
			pass

		try:
			threads = os.environ.get("OMP_NUM_THREADS") or os.environ.get("SLURM_CPUS_PER_TASK")
			if threads:
				n = int(max(1, int(threads)))
				torch.set_num_threads(n)
				if hasattr(torch, "set_num_interop_threads"):
					torch.set_num_interop_threads(int(max(1, min(4, n))))
		except Exception:
			pass

		return torch, mgp
	except Exception:
		return None


if __name__ == "__main__":
	main()

