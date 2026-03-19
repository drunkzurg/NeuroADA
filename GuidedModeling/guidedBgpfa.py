"""guidedBgpfa.py — decoder-guided bGPFA (SCAFFOLD)

This module is a *single-program* entrypoint intended to:
1) Build the trial-range tensor with this project's semantics.
2) Fit bGPFA (mgplvm-pytorch) with chosen hyperparameters.
3) Run a simple linear decoder on inferred latents.

Important: this is a scaffold only. The core functions raise
NotImplementedError until we implement them in the next step.

Design goals
------------
- No command-line args; configure via top-level parameters below.
- Explicit "mode" routing:
    - decode_press
    - decode_condition
    - decode_cue
- Support multiple subjects via multiple CSV paths, but start with 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


# ============================================================
# Top-level parameters (NO CLI)
# ============================================================

MODE: Literal["decode_press", "decode_condition", "decode_cue"] = "decode_press"

# Multi-subject support (scaffold). For now, we only run the first path.
SUBJECTS: int = 1
CSV_PATHS: list[str] = [
	# Example:
	# r"csv_out\PFC_str_6.csv",
]

# Optional mapping from CSV -> rat_id (subject id).
#
# Your convention: each CSV file corresponds to one subject/rat.
# If you provide multiple CSV_PATHS, set CSV_RAT_IDS to the same length so we
# can select the correct file by RAT_ID.
CSV_RAT_IDS: list[int] = [
	# Example:
	# 7,
]

# Trial-range selection / semantics
#
# RAT_ID serves two purposes:
# 1) If you provided CSV_RAT_IDS, it selects WHICH subject file to run.
# 2) Inside a CSV, future code can use it to filter if files ever contain
#    multiple rats. (Your stated convention is: one file == one rat.)
RAT_ID: int | None = None
TRIAL_MIN: int = 50
TRIAL_MAX: int = 150
DS_TRIAL_TYPE: Literal["plus", "minus", "both"] = "plus"

# Optional time window (seconds; applied after tensor building)
TMIN_SEC: float | None = -1.0
TMAX_SEC: float | None = 3.5


# ============================================================
# bGPFA hyperparameters (scaffold)
# ============================================================


@dataclass(frozen=True)
class BgpfaConfig:
	# These mirror the project defaults used in bgpfaRangeTrial.py
	d_fit: int = 5
	ell0_bins: float = 4.0
	rho: float = 2.0
	max_steps: int = 10000
	n_mc: int = 20
	lrate: float = 3e-2
	ard: bool = True
	learn_sigma: bool = False

	# Measurement noise settings
	sigma_within_behavior: bool = True
	sigma_scale: float = 1.0
	sigma_agg: Literal["rms", "mean"] = "rms"


# ============================================================
# Decoder hyperparameters (scaffold)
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
	n_shuffles: int = 50
	reg: float = 1e-6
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
	mode: Literal["decode_press", "decode_condition", "decode_cue"]
	selection: TrialSelection
	bgpfa: BgpfaConfig
	decoder: DecoderConfig
	subjects: list[SubjectSpec]


# ============================================================
# Results containers (scaffold)
# ============================================================


@dataclass(frozen=True)
class BgpfaFitResult:
	"""Placeholder container for fitted bGPFA outputs."""
	lat_mu: np.ndarray  # (n_trials, T, d_fit)
	order: np.ndarray  # (d_fit,)
	t_sec: np.ndarray  # (T,)
	trial_nums: np.ndarray  # (n_trials,)
	press_mask: np.ndarray  # (n_trials,)
	trial_type: np.ndarray | None
	condition: str | None


@dataclass(frozen=True)
class DecoderResult:
	"""Placeholder container for decoder outputs."""
	win_t0: np.ndarray
	win_t1: np.ndarray
	win_tc: np.ndarray
	deltaA_win: np.ndarray
	chosen_window: tuple[float, float]
	A_fixed: np.ndarray
	A_shuf_fixed: np.ndarray
	deltaA_fixed: np.ndarray


# ============================================================
# Core pipeline functions (STUBS; implement later)
# ============================================================


def build_trial_range_tensor_for_subject(*, subject: SubjectSpec, selection: TrialSelection):
	"""Load a CSV and build Y_trials + labels according to project semantics.

	Expected to return (scaffold):
	- Y_trials: (n_trials, n_cells, T)
	- t_sec: (T,)
	- trial_nums: (n_trials,)
	- press_mask: (n_trials,)
	- trial_type: (n_trials,) or None
	- behavior: (n_trials,) or None (raw)
	- condition: str | None
	"""
	raise NotImplementedError("TODO: implement trial tensor building in guidedBgpfa.py")


def fit_bgpfa_guided(*, Y_trials: np.ndarray, t_sec: np.ndarray, trial_nums: np.ndarray, press_mask: np.ndarray, trial_type: np.ndarray | None, condition: str | None, cfg: BgpfaConfig) -> BgpfaFitResult:
	"""Fit bGPFA and return latents + metadata.

	Implementation will likely reuse logic from bgpfaRangeTrial.py (sigma estimate,
	mgplvm initialization, ARD ordering, and posterior latent extraction).
	"""
	raise NotImplementedError("TODO: implement bGPFA fitting in guidedBgpfa.py")


def decode_from_latents_guided(*, fit: BgpfaFitResult, mode: Literal["decode_press", "decode_condition", "decode_cue"], cfg: DecoderConfig) -> DecoderResult:
	"""Run the requested decoder mode on latents.

	For now we will implement:
	- decode_press: y = press_mask

	Later:
	- decode_condition: y = condition label (per trial or per subject)
	- decode_cue: y = cue type / trial_type (DS+/DS- or multi-class)
	"""
	raise NotImplementedError("TODO: implement decoding in guidedBgpfa.py")


def export_guided_outputs(*, out_dir: Path, subject: SubjectSpec, cfg: GuidedRunConfig, fit: BgpfaFitResult, dec: DecoderResult) -> None:
	"""Export plots/NPZs.

	Planned outputs:
	- bGPFA latents NPZ (schema compatible with masterDecoder.py)
	- Combined plot: window-search + fixed-plane scoring over time
	- 3D plane widget (interactive) optional; save a static view optionally
	"""
	raise NotImplementedError("TODO: implement export in guidedBgpfa.py")


# ============================================================
# Orchestration
# ============================================================


def _build_config_from_top_level() -> GuidedRunConfig:
	if int(SUBJECTS) < 1:
		raise ValueError("SUBJECTS must be >= 1")
	if not CSV_PATHS:
		raise ValueError("CSV_PATHS is empty; add at least one CSV path")
	if CSV_RAT_IDS and (len(CSV_RAT_IDS) != len(CSV_PATHS)):
		raise ValueError("CSV_RAT_IDS must be empty or the same length as CSV_PATHS")

	# Build subject list from paths (+ optional rat-id mapping)
	subjects_all: list[SubjectSpec] = []
	for i, p in enumerate([Path(p) for p in CSV_PATHS]):
		if not p.exists():
			raise FileNotFoundError(f"CSV not found: {p}")
		rat_id_for_path = int(CSV_RAT_IDS[i]) if CSV_RAT_IDS else None
		subjects_all.append(SubjectSpec(csv_path=p, rat_id=rat_id_for_path))

	# If RAT_ID is provided and we have a mapping, select the matching subject.
	if RAT_ID is not None and CSV_RAT_IDS:
		subjects_all = [s for s in subjects_all if s.rat_id == int(RAT_ID)]
		if not subjects_all:
			raise ValueError(f"No CSV_PATHS matched RAT_ID={int(RAT_ID)} via CSV_RAT_IDS")

	# Only use first N selected subjects.
	subjects = subjects_all[: int(SUBJECTS)]

	selection = TrialSelection(
		trial_min=int(TRIAL_MIN),
		trial_max=int(TRIAL_MAX),
		ds_trial_type=str(DS_TRIAL_TYPE).lower(),
		tmin_sec=TMIN_SEC,
		tmax_sec=TMAX_SEC,
	)

	bgpfa_cfg = BgpfaConfig()
	dec_cfg = DecoderConfig()

	return GuidedRunConfig(
		mode=str(MODE).lower(),
		selection=selection,
		bgpfa=bgpfa_cfg,
		decoder=dec_cfg,
		subjects=subjects,
	)


def run_guided_bgpfa(cfg: GuidedRunConfig) -> None:
	"""Run the full pipeline.

	Scaffold behavior:
	- Only supports a single subject initially.
	- Will be extended later to multi-subject training and cross-subject decoding.
	"""
	if int(len(cfg.subjects)) != 1:
		raise NotImplementedError("Scaffold: currently only supports 1 subject")

	subj = cfg.subjects[0]
	print(f"guidedBgpfa | mode={cfg.mode} | subject={subj.csv_path}")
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
	) = build_trial_range_tensor_for_subject(subject=subj, selection=cfg.selection)

	# 2) Fit bGPFA
	fit = fit_bgpfa_guided(
		Y_trials=Y_trials,
		t_sec=t_sec,
		trial_nums=trial_nums,
		press_mask=press_mask,
		trial_type=trial_type,
		condition=condition,
		cfg=cfg.bgpfa,
	)

	# 3) Decode
	dec = decode_from_latents_guided(fit=fit, mode=cfg.mode, cfg=cfg.decoder)

	# 4) Export
	out_dir = Path("csv_out") / "guided_bgpfa"
	export_guided_outputs(out_dir=out_dir, subject=subj, cfg=cfg, fit=fit, dec=dec)


def main() -> None:
	cfg = _build_config_from_top_level()
	run_guided_bgpfa(cfg)


if __name__ == "__main__":
	main()

