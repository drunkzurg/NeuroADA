
"""latentDL.py — deep-learning-ready pipeline for 3D latent trajectories.

This script is the starting point for the workflow discussed in chat:

1) Load multiple bGPFA latent exports (`*_latents.npz`) where each file is
   typically one subject/rat (≈100 trials).
2) Convert 3D trajectories into coordinate-agnostic (rotation/translation
   invariant) trajectory features.
3) Run a strong, low-overfitting baseline (regularized LDA) under
   leave-one-rat-out evaluation.

Why invariants?
-------------
bGPFA latent spaces are not identifiable across independent fits: rotations and
permutations of latent dimensions can change arbitrarily across rats/models.
Using invariant geometric/kinematic features makes cross-rat learning feasible
without requiring explicit latent alignment.

This file intentionally keeps dependencies minimal (numpy only) and reuses the
canonical NPZ loader from `masterDecoder.py`.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Literal

import numpy as np

from masterDecoder import LatentsDataset, load_latents_npz, validate_dataset


# ------------------------------ Utilities ------------------------------


def _as_path_list(paths_or_globs: list[str]) -> list[Path]:
	out: list[Path] = []
	for s in paths_or_globs:
		s = str(s).strip().strip("\"")
		if not s:
			continue
		p = Path(s)
		if p.exists():
			out.append(p)
			continue
		# Treat as glob. Use glob.glob so absolute patterns work on Windows.
		hits = sorted(glob.glob(s, recursive=True))
		if hits:
			out.extend([Path(h) for h in hits if Path(h).is_file()])
		else:
			# Fallback: glob relative to cwd.
			rel_hits = sorted(Path(".").glob(s))
			out.extend([h for h in rel_hits if h.is_file()])
	# De-dupe while preserving order.
	seen: set[str] = set()
	out2: list[Path] = []
	for p in out:
		key = str(p.resolve())
		if key in seen:
			continue
		seen.add(key)
		out2.append(p)
	return out2


def _safe_float(x: object, default: float) -> float:
	try:
		return float(x)
	except Exception:
		return float(default)


def _rankdata_average_ties(x: np.ndarray) -> np.ndarray:
	"""Return 1-based ranks with average ranks for ties (like scipy.stats.rankdata).

	Works on 1D arrays.
	"""
	x = np.asarray(x, dtype=float).ravel()
	n = int(x.size)
	if n == 0:
		return np.zeros((0,), dtype=float)
	order = np.argsort(x, kind="mergesort")
	xs = x[order]
	ranks = np.empty((n,), dtype=float)
	i = 0
	# ranks are 1..n
	while i < n:
		j = i + 1
		while j < n and xs[j] == xs[i]:
			j += 1
		# average rank for [i, j)
		r0 = i + 1
		r1 = j
		ravg = 0.5 * (r0 + r1)
		ranks[order[i:j]] = ravg
		i = j
	return ranks


def auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
	"""Compute ROC-AUC for binary labels using Mann–Whitney U / rank statistic."""
	y_true = np.asarray(y_true, dtype=int).ravel()
	y_score = np.asarray(y_score, dtype=float).ravel()
	if y_true.size != y_score.size:
		raise ValueError("y_true and y_score size mismatch")
	pos = y_true > 0
	neg = ~pos
	n_pos = int(np.sum(pos))
	n_neg = int(np.sum(neg))
	if n_pos < 1 or n_neg < 1:
		return float("nan")
	ranks = _rankdata_average_ties(y_score)
	sum_ranks_pos = float(np.sum(ranks[pos]))
	# U for positive class
	u_pos = sum_ranks_pos - (n_pos * (n_pos + 1) / 2.0)
	auc = u_pos / float(max(1, n_pos * n_neg))
	return float(auc)


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
	y_true = np.asarray(y_true, dtype=int).ravel()
	y_pred = np.asarray(y_pred, dtype=int).ravel()
	pos = y_true > 0
	neg = ~pos
	if int(np.sum(pos)) < 1 or int(np.sum(neg)) < 1:
		return float("nan")
	tpr = float(np.mean(y_pred[pos] > 0))
	tnr = float(np.mean(y_pred[neg] <= 0))
	return 0.5 * (tpr + tnr)


def _standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	X = np.asarray(X, dtype=float)
	mu = np.mean(X, axis=0)
	sd = np.std(X, axis=0)
	sd = np.where(sd < 1e-12, 1.0, sd)
	return mu.astype(float), sd.astype(float)


def _standardize_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
	X = np.asarray(X, dtype=float)
	return (X - mu[None, :]) / sd[None, :]


# ------------------------------ Features ------------------------------


@dataclass(frozen=True)
class FeatureConfig:
	tmin: float | None = None
	tmax: float | None = None
	baseline_tmax: float = 0.0
	post_tmin: float = 0.0
	flatness_win_bins: int = 11
	eps: float = 1e-8


@dataclass(frozen=True)
class FeaturesOut:
	X_summary: np.ndarray  # (n_trials, n_feat)
	feat_names: list[str]
	y: np.ndarray  # (n_trials,)
	t_sec: np.ndarray  # (T,)
	group_id: str
	rat_id: int | None
	npz_path: Path


@dataclass(frozen=True)
class ChannelsOut:
	X_ch: np.ndarray  # (n_trials, T, n_chan)
	chan_names: list[str]
	y: np.ndarray  # (n_trials,)
	t_sec: np.ndarray  # (T,)
	group_id: str
	rat_id: int | None
	npz_path: Path


def _choose_dims(ds: LatentsDataset, *, mode: Literal["ard_top3", "manual"], manual: str) -> np.ndarray:
	d_lat = int(ds.lat_mu.shape[2])
	if d_lat < 1:
		raise ValueError("lat_mu has no latent dimensions")
	if mode == "manual":
		parts = [p.strip() for p in str(manual).split(",") if p.strip()]
		idx: list[int] = []
		for p in parts[:3]:
			try:
				idx.append(int(p))
			except Exception:
				pass
		if len(idx) < 3:
			idx = (idx + [0, 1, 2])[:3]
		idx = [max(0, min(d_lat - 1, int(k))) for k in idx]
		return np.asarray(idx, dtype=int)
	# ARD order is "best dims first"; take first 3 indices.
	order = np.asarray(ds.order, dtype=int).ravel()
	if int(order.size) >= 3:
		idx = order[:3]
	else:
		idx = np.asarray([0, 1, 2], dtype=int)
	idx = np.clip(idx, 0, max(0, d_lat - 1)).astype(int)
	return idx


def _slice_time(lat3: np.ndarray, t_sec: np.ndarray, *, tmin: float | None, tmax: float | None) -> tuple[np.ndarray, np.ndarray]:
	lat3 = np.asarray(lat3, dtype=float)
	t_sec = np.asarray(t_sec, dtype=float).ravel()
	if lat3.ndim != 3:
		raise ValueError("lat3 must be (n_trials,T,3)")
	T = int(lat3.shape[1])
	if int(t_sec.size) != int(T):
		raise ValueError("t_sec length mismatch")
	if tmin is None and tmax is None:
		return lat3, t_sec
	t0 = float(tmin) if tmin is not None else float(np.min(t_sec))
	t1 = float(tmax) if tmax is not None else float(np.max(t_sec))
	if t1 < t0:
		t0, t1 = t1, t0
	mask = (t_sec >= t0) & (t_sec <= t1)
	idx = np.flatnonzero(mask)
	if int(idx.size) < 3:
		raise ValueError("time slicing produced <3 bins; widen tmin/tmax")
	return lat3[:, idx, :], t_sec[idx]



def _flatness_score(x: np.ndarray, *, eps: float) -> float:
	"""Rotation-invariant flatness in [0,1] based on best-fit plane thickness.

	Interpretation:
	- Fit the least-squares plane via PCA on centered points.
	- The variance orthogonal to that plane is the smallest covariance eigenvalue.
	- thickness = lambda_min / sum(lambda)
	- flatness = 1 - thickness

	Notes:
	- flatness≈1 means the trajectory is thin relative to a plane (or even a line).
	- flatness smaller means the trajectory explores 3D volume more.
	"""
	x = np.asarray(x, dtype=float)
	if x.ndim != 2 or int(x.shape[1]) != 3:
		raise ValueError("x must be (M,3)")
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
		return 0.0
	thickness = float(evals[0] / s)
	return float(1.0 - thickness)


@dataclass(frozen=True)
class TrajectoryState:
	# x/v/a are centered to baseline centroid: (n_trials, T, 3)
	x: np.ndarray
	v: np.ndarray
	a: np.ndarray
	r: np.ndarray
	speed: np.ndarray
	accel: np.ndarray
	curv: np.ndarray
	turn_angle: np.ndarray
	tt: np.ndarray  # (T,)
	baseline_mask: np.ndarray  # (T,)
	post_mask: np.ndarray  # (T,)
	eps: float


def _build_state_from_latents(ds: LatentsDataset, *, cfg: FeatureConfig, dims: np.ndarray) -> TrajectoryState:
	validate_dataset(ds)
	dims = np.asarray(dims, dtype=int).ravel()
	if int(dims.size) != 3:
		raise ValueError("dims must be 3 indices")
	lat = np.asarray(ds.lat_mu, dtype=float)
	lat3 = lat[:, :, dims]
	t_sec = np.asarray(ds.t_sec, dtype=float).ravel()
	lat3, t_sec = _slice_time(lat3, t_sec, tmin=cfg.tmin, tmax=cfg.tmax)
	if lat3.ndim != 3 or int(lat3.shape[2]) != 3:
		raise ValueError("lat3 must be (n_trials,T,3)")
	n_trials, T, _ = (int(lat3.shape[0]), int(lat3.shape[1]), int(lat3.shape[2]))
	if n_trials < 2:
		raise ValueError("need >=2 trials")
	if T < 5:
		raise ValueError("need >=5 time bins")

	tt = np.asarray(t_sec, dtype=float)
	baseline_mask = tt <= float(cfg.baseline_tmax)
	if int(np.sum(baseline_mask)) < 2:
		# fallback: first 10% of bins
		n0 = max(2, int(round(0.10 * T)))
		baseline_mask = np.zeros((T,), dtype=bool)
		baseline_mask[:n0] = True
	post_mask = tt >= float(cfg.post_tmin)
	if int(np.sum(post_mask)) < 3:
		post_mask = ~baseline_mask

	base = np.mean(lat3[:, baseline_mask, :], axis=1, keepdims=True)  # (n,1,3)
	x = lat3 - base

	# Derivatives using actual time spacing.
	try:
		v = np.gradient(x, tt, axis=1)
	except Exception:
		dt = float(np.median(np.diff(tt))) if int(tt.size) >= 2 else 1.0
		v = np.gradient(x, dt, axis=1)
	try:
		a = np.gradient(v, tt, axis=1)
	except Exception:
		dt = float(np.median(np.diff(tt))) if int(tt.size) >= 2 else 1.0
		a = np.gradient(v, dt, axis=1)

	r = np.linalg.norm(x, axis=2)
	speed = np.linalg.norm(v, axis=2)
	accel = np.linalg.norm(a, axis=2)

	# Curvature magnitude: ||v x a|| / ||v||^3
	cross = np.cross(v, a, axis=2)
	num = np.linalg.norm(cross, axis=2)
	den = np.maximum(np.power(np.maximum(speed, cfg.eps), 3.0), cfg.eps)
	curv = num / den

	# Turn severity: angle between consecutive velocity vectors (radians)
	turn_angle = np.zeros((n_trials, T), dtype=float)
	# angle at t uses v[t-1] and v[t]
	v1 = v[:, 1:, :]
	v0 = v[:, :-1, :]
	dot = np.sum(v1 * v0, axis=2)
	n1 = np.linalg.norm(v1, axis=2)
	n0 = np.linalg.norm(v0, axis=2)
	den2 = np.maximum(n1 * n0, float(cfg.eps))
	cc = np.clip(dot / den2, -1.0, 1.0)
	turn_angle[:, 1:] = np.arccos(cc)

	return TrajectoryState(
		x=np.asarray(x, dtype=float),
		v=np.asarray(v, dtype=float),
		a=np.asarray(a, dtype=float),
		r=np.asarray(r, dtype=float),
		speed=np.asarray(speed, dtype=float),
		accel=np.asarray(accel, dtype=float),
		curv=np.asarray(curv, dtype=float),
		turn_angle=np.asarray(turn_angle, dtype=float),
		tt=np.asarray(tt, dtype=float),
		baseline_mask=np.asarray(baseline_mask, dtype=bool),
		post_mask=np.asarray(post_mask, dtype=bool),
		eps=float(cfg.eps),
	)


def _sliding_window_flatness(x: np.ndarray, *, win_bins: int, eps: float) -> np.ndarray:
	"""Compute flatness(t) using a centered sliding window over x.

	x: (n_trials,T,3) baseline-centered.
	Returns: (n_trials,T) where each timepoint uses PCA plane fit over the window.
	"""
	x = np.asarray(x, dtype=float)
	if x.ndim != 3 or int(x.shape[2]) != 3:
		raise ValueError("x must be (n_trials,T,3)")
	n, T, _ = (int(x.shape[0]), int(x.shape[1]), int(x.shape[2]))
	win = int(max(3, win_bins))
	if win % 2 == 0:
		win += 1
	h = win // 2
	out = np.zeros((n, T), dtype=float)
	for t in range(T):
		i0 = max(0, t - h)
		i1 = min(T, t + h + 1)
		# Compute per-trial flatness on windowed points.
		for i in range(n):
			out[i, t] = _flatness_score(x[i, i0:i1, :], eps=float(eps))
	return out


ChannelBuilder = Callable[[TrajectoryState, FeatureConfig], np.ndarray]


def _ch_distance(st: TrajectoryState, cfg: FeatureConfig) -> np.ndarray:
	return np.asarray(st.r, dtype=float)


def _ch_speed(st: TrajectoryState, cfg: FeatureConfig) -> np.ndarray:
	return np.asarray(st.speed, dtype=float)


def _ch_accel(st: TrajectoryState, cfg: FeatureConfig) -> np.ndarray:
	return np.asarray(st.accel, dtype=float)


def _ch_curvature(st: TrajectoryState, cfg: FeatureConfig) -> np.ndarray:
	return np.asarray(st.curv, dtype=float)


def _ch_turn_angle(st: TrajectoryState, cfg: FeatureConfig) -> np.ndarray:
	return np.asarray(st.turn_angle, dtype=float)


def _ch_flatness(st: TrajectoryState, cfg: FeatureConfig) -> np.ndarray:
	return _sliding_window_flatness(st.x, win_bins=int(cfg.flatness_win_bins), eps=float(cfg.eps))


CHANNELS: dict[str, ChannelBuilder] = {
	"distance": _ch_distance,
	"speed": _ch_speed,
	"accel": _ch_accel,
	"curvature": _ch_curvature,
	"turn_angle": _ch_turn_angle,
	"flatness": _ch_flatness,
}


def compute_invariant_time_series_channels(
	ds: LatentsDataset,
	*,
	cfg: FeatureConfig,
	dims: np.ndarray,
	group_id: str,
	npz_path: Path,
	channels: list[str],
) -> ChannelsOut:
	"""Compute per-timepoint channels (n_trials,T,n_chan) for trajectory properties."""
	st = _build_state_from_latents(ds, cfg=cfg, dims=dims)
	y = np.asarray(ds.press_mask, dtype=bool).astype(int).ravel()
	if int(y.size) != int(st.x.shape[0]):
		raise ValueError("press_mask mismatch")

	chan_list: list[np.ndarray] = []
	chan_names: list[str] = []
	for name in channels:
		key = str(name).strip().lower()
		if not key:
			continue
		if key not in CHANNELS:
			raise ValueError(f"Unknown channel: {key!r}. Known: {sorted(CHANNELS.keys())}")
		arr = CHANNELS[key](st, cfg)
		arr = np.asarray(arr, dtype=float)
		if arr.shape != (int(st.x.shape[0]), int(st.x.shape[1])):
			raise ValueError(f"channel {key!r} returned wrong shape {arr.shape}")
		# Replace non-finite with per-trial medians.
		bad = ~np.isfinite(arr)
		if bool(np.any(bad)):
			med = np.nanmedian(arr, axis=1)
			for i in range(int(arr.shape[0])):
				mask_i = bad[i]
				if bool(np.any(mask_i)):
					fill = float(med[i]) if np.isfinite(med[i]) else 0.0
					arr[i, mask_i] = fill
		chan_list.append(arr)
		chan_names.append(key)

	if not chan_list:
		raise ValueError("No channels selected")
	X_ch = np.stack(chan_list, axis=2).astype(float)
	return ChannelsOut(
		X_ch=X_ch,
		chan_names=chan_names,
		y=y.astype(int),
		t_sec=np.asarray(st.tt, dtype=float),
		group_id=str(group_id),
		rat_id=ds.rat_id,
		npz_path=Path(npz_path),
	)


def compute_invariant_summary_features(
	ds: LatentsDataset,
	*,
	cfg: FeatureConfig,
	dims: np.ndarray,
	group_id: str,
	npz_path: Path,
) -> FeaturesOut:
	"""Compute invariant, per-trial summary features from a 3D trajectory."""
	st = _build_state_from_latents(ds, cfg=cfg, dims=dims)
	n_trials, T, _ = (int(st.x.shape[0]), int(st.x.shape[1]), int(st.x.shape[2]))
	y = np.asarray(ds.press_mask, dtype=bool).astype(int).ravel()
	if int(y.size) != int(n_trials):
		raise ValueError("press_mask mismatch")

	tt = np.asarray(st.tt, dtype=float)
	baseline_mask = np.asarray(st.baseline_mask, dtype=bool)
	post_mask = np.asarray(st.post_mask, dtype=bool)

	x = np.asarray(st.x, dtype=float)
	r = np.asarray(st.r, dtype=float)
	speed = np.asarray(st.speed, dtype=float)
	accel = np.asarray(st.accel, dtype=float)
	curv = np.asarray(st.curv, dtype=float)
	turn_angle = np.asarray(st.turn_angle, dtype=float)

	def _safe_argmax(arr: np.ndarray) -> np.ndarray:
		arr = np.asarray(arr, dtype=float)
		# if all nan, return 0
		out = np.zeros((arr.shape[0],), dtype=int)
		for i in range(int(arr.shape[0])):
			ai = arr[i]
			if not np.isfinite(ai).any():
				out[i] = 0
			else:
				out[i] = int(np.nanargmax(ai))
		return out

	# Summary features (all rotation/translation invariant)
	r_post = r[:, post_mask]
	sp_post = speed[:, post_mask]
	ac_post = accel[:, post_mask]
	cv_post = curv[:, post_mask]
	ta_post = turn_angle[:, post_mask]

	max_r = np.nanmax(r_post, axis=1)
	idx_max_r = _safe_argmax(r_post)
	t_at_max_r = tt[np.flatnonzero(post_mask)][idx_max_r]

	max_speed = np.nanmax(sp_post, axis=1)
	idx_max_speed = _safe_argmax(sp_post)
	t_at_max_speed = tt[np.flatnonzero(post_mask)][idx_max_speed]

	max_curv = np.nanmax(cv_post, axis=1)
	idx_max_curv = _safe_argmax(cv_post)
	t_at_max_curv = tt[np.flatnonzero(post_mask)][idx_max_curv]

	mean_r = np.nanmean(r_post, axis=1)
	mean_speed = np.nanmean(sp_post, axis=1)
	mean_accel = np.nanmean(ac_post, axis=1)
	mean_curv = np.nanmean(cv_post, axis=1)
	mean_turn = np.nanmean(ta_post, axis=1)
	max_turn = np.nanmax(ta_post, axis=1)

	r_end = r[:, -1]
	sp_end = speed[:, -1]
	return_ratio = r_end / np.maximum(max_r, cfg.eps)
	# Planarity over post window.
	flatness = np.asarray([
		_flatness_score(x[i, post_mask, :], eps=float(cfg.eps)) for i in range(n_trials)
	], dtype=float)

	# A light measure of baseline spread (how tight the baseline is).
	base_spread = np.nanmean(np.linalg.norm(x[:, baseline_mask, :], axis=2), axis=1)

	feat_names = [
		"max_r",
		"t_at_max_r",
		"mean_r",
		"max_speed",
		"t_at_max_speed",
		"mean_speed",
		"mean_accel",
		"max_curv",
		"t_at_max_curv",
		"mean_curv",
		"mean_turn",
		"max_turn",
		"flatness",
		"r_end",
		"speed_end",
		"return_ratio",
		"baseline_spread",
	]
	X_summary = np.stack(
		[
			max_r,
			t_at_max_r,
			mean_r,
			max_speed,
			t_at_max_speed,
			mean_speed,
			mean_accel,
			max_curv,
			t_at_max_curv,
			mean_curv,
			mean_turn,
			max_turn,
			flatness,
			r_end,
			sp_end,
			return_ratio,
			base_spread,
		],
		axis=1,
	).astype(float)

	# Replace non-finite with column means (keeps LDA stable).
	for j in range(int(X_summary.shape[1])):
		col = X_summary[:, j]
		bad = ~np.isfinite(col)
		if bool(np.any(bad)):
			m = float(np.nanmean(col)) if np.isfinite(np.nanmean(col)) else 0.0
			col[bad] = m
			X_summary[:, j] = col

	return FeaturesOut(
		X_summary=X_summary,
		feat_names=feat_names,
		y=y.astype(int),
		t_sec=tt.astype(float),
		group_id=str(group_id),
		rat_id=ds.rat_id,
		npz_path=Path(npz_path),
	)


# ------------------------------ Plotting ------------------------------


def plot_channels_mean_curves(ch: ChannelsOut, *, out_dir: Path) -> None:
	"""Write one plot per channel: mean±SEM for press vs no-press over time."""
	try:
		import matplotlib
		matplotlib.use("Agg")
		import matplotlib.pyplot as plt
	except Exception:
		return

	out_dir.mkdir(parents=True, exist_ok=True)
	X = np.asarray(ch.X_ch, dtype=float)
	y = np.asarray(ch.y, dtype=int).ravel()
	tt = np.asarray(ch.t_sec, dtype=float).ravel()
	pos = y > 0
	neg = ~pos

	def _mean_sem(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		A = np.asarray(A, dtype=float)
		mu = np.nanmean(A, axis=0)
		n = int(A.shape[0])
		se = np.nanstd(A, axis=0) / float(max(1, n)) ** 0.5
		return mu, se

	for j, name in enumerate(ch.chan_names):
		fig = plt.figure(figsize=(8.6, 3.6))
		ax = fig.add_subplot(1, 1, 1)
		A = X[pos, :, j]
		B = X[neg, :, j]
		mu1, se1 = _mean_sem(A) if int(np.sum(pos)) > 0 else (np.full_like(tt, np.nan), np.full_like(tt, np.nan))
		mu0, se0 = _mean_sem(B) if int(np.sum(neg)) > 0 else (np.full_like(tt, np.nan), np.full_like(tt, np.nan))
		ax.plot(tt, mu1, label=f"press (n={int(np.sum(pos))})")
		ax.fill_between(tt, mu1 - se1, mu1 + se1, alpha=0.20)
		ax.plot(tt, mu0, label=f"no-press (n={int(np.sum(neg))})")
		ax.fill_between(tt, mu0 - se0, mu0 + se0, alpha=0.20)
		ax.axvline(0.0, color="k", lw=1, alpha=0.35)
		ax.set_title(f"{ch.group_id}: {name}")
		ax.set_xlabel("time (s)")
		ax.set_ylabel(name)
		ax.legend(loc="best", fontsize=9)
		fig.tight_layout()
		fig.savefig(out_dir / f"{name}.png", dpi=160)
		plt.close(fig)


# ------------------------------ Sliding-window decoding ------------------------------


def _window_aggregate_features(X_ch: np.ndarray, *, i0: int, i1: int, agg: Literal["mean", "max"] = "mean") -> np.ndarray:
	"""Aggregate time-series channels into a per-trial feature vector for a window."""
	X_ch = np.asarray(X_ch, dtype=float)
	if X_ch.ndim != 3:
		raise ValueError("X_ch must be (n_trials,T,n_chan)")
	if i1 <= i0:
		raise ValueError("empty window")
	if str(agg) == "max":
		return np.nanmax(X_ch[:, i0:i1, :], axis=1)
	return np.nanmean(X_ch[:, i0:i1, :], axis=1)


@dataclass(frozen=True)
class WindowPoint:
	i0: int
	i1: int
	t0: float
	t1: float
	auc: float
	bal_acc: float


def decode_fixed_window_curve_within_group(
	ch: ChannelsOut,
	*,
	win_len_bins: int,
	step_bins: int,
	n_splits: int,
	seed: int,
	reg: float,
	agg: Literal["mean", "max"] = "mean",
) -> list[WindowPoint]:
	"""Within-group K-fold decoding for each sliding window (fixed length)."""
	X = np.asarray(ch.X_ch, dtype=float)
	y = np.asarray(ch.y, dtype=int).ravel()
	tt = np.asarray(ch.t_sec, dtype=float).ravel()
	n_trials, T, _n_chan = (int(X.shape[0]), int(X.shape[1]), int(X.shape[2]))
	win = int(max(3, win_len_bins))
	step = int(max(1, step_bins))
	if win > T:
		raise ValueError("window length exceeds T")
	folds = _kfold_indices(y, int(n_splits), int(seed))
	out: list[WindowPoint] = []
	for i0 in range(0, T - win + 1, step):
		i1 = i0 + win
		Xw = _window_aggregate_features(X, i0=i0, i1=i1, agg=str(agg))
		auc_f: list[float] = []
		bal_f: list[float] = []
		for (tr, te) in folds:
			X_train = Xw[tr]
			y_train = y[tr]
			X_test = Xw[te]
			y_test = y[te]
			mu, sd = _standardize_fit(X_train)
			Xtr = _standardize_apply(X_train, mu, sd)
			Xte = _standardize_apply(X_test, mu, sd)
			w, b = _fit_lda_binary_local(Xtr, y_train, reg=float(reg))
			scores = (Xte @ w + float(b)).astype(float)
			auc_f.append(auc_roc(y_test, scores))
			yhat = (scores > 0).astype(int)
			bal_f.append(balanced_accuracy(y_test, yhat))
		auc = float(np.nanmean(auc_f))
		bal = float(np.nanmean(bal_f))
		out.append(WindowPoint(i0=i0, i1=i1, t0=float(tt[i0]), t1=float(tt[i1 - 1]), auc=auc, bal_acc=bal))
	return out


def decode_fixed_window_curve_loro(
	chs: list[ChannelsOut],
	*,
	win_len_bins: int,
	step_bins: int,
	reg: float,
	agg: Literal["mean", "max"] = "mean",
) -> dict[str, list[WindowPoint]]:
	"""Leave-one-group-out decoding curve; returns per-heldout-group window results."""
	if len(chs) < 2:
		raise ValueError("need >=2 groups")
	# Require shared time axis length for now.
	T0 = int(chs[0].X_ch.shape[1])
	for c in chs:
		if int(c.X_ch.shape[1]) != int(T0):
			raise ValueError("all groups must have same T for LORO window decoding")
	win = int(max(3, win_len_bins))
	step = int(max(1, step_bins))
	if win > T0:
		raise ValueError("window length exceeds T")

	results: dict[str, list[WindowPoint]] = {}
	for k in range(len(chs)):
		test = chs[k]
		train_list = chs[:k] + chs[k + 1 :]
		X_train_full = np.concatenate([c.X_ch for c in train_list], axis=0)
		y_train_full = np.concatenate([c.y for c in train_list], axis=0)
		X_test_full = np.asarray(test.X_ch, dtype=float)
		y_test = np.asarray(test.y, dtype=int).ravel()
		tt = np.asarray(test.t_sec, dtype=float).ravel()

		out: list[WindowPoint] = []
		for i0 in range(0, T0 - win + 1, step):
			i1 = i0 + win
			Xtr_w = _window_aggregate_features(X_train_full, i0=i0, i1=i1, agg=str(agg))
			Xte_w = _window_aggregate_features(X_test_full, i0=i0, i1=i1, agg=str(agg))
			mu, sd = _standardize_fit(Xtr_w)
			Xtr = _standardize_apply(Xtr_w, mu, sd)
			Xte = _standardize_apply(Xte_w, mu, sd)
			w, b = _fit_lda_binary_local(Xtr, y_train_full, reg=float(reg))
			scores = (Xte @ w + float(b)).astype(float)
			auc = auc_roc(y_test, scores)
			yhat = (scores > 0).astype(int)
			bal = balanced_accuracy(y_test, yhat)
			out.append(WindowPoint(i0=i0, i1=i1, t0=float(tt[i0]), t1=float(tt[i1 - 1]), auc=float(auc), bal_acc=float(bal)))
		results[str(test.group_id)] = out
	return results


# ------------------------------ Baseline model (LDA) ------------------------------


def _fit_lda_binary_local(
	X: np.ndarray,
	y: np.ndarray,
	*,
	reg: float,
) -> tuple[np.ndarray, float]:
	"""Minimal regularized 2-class LDA; returns (w, b) for scores = X@w + b."""
	X = np.asarray(X, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	cls1 = y > 0
	cls0 = ~cls1
	if int(np.sum(cls1)) < 2 or int(np.sum(cls0)) < 2:
		raise ValueError("need >=2 samples per class")
	mu1 = X[cls1].mean(axis=0)
	mu0 = X[cls0].mean(axis=0)
	X1c = X[cls1] - mu1
	X0c = X[cls0] - mu0
	S = (X1c.T @ X1c + X0c.T @ X0c) / float(max(X.shape[0] - 2, 1))
	S = S + float(reg) * np.eye(int(X.shape[1]), dtype=float)
	try:
		w = np.linalg.solve(S, (mu1 - mu0))
	except np.linalg.LinAlgError:
		w = np.linalg.pinv(S) @ (mu1 - mu0)
	# Equal priors for stability across folds.
	b = -0.5 * float((mu1 + mu0) @ w)
	return np.asarray(w, dtype=float), float(b)


@dataclass(frozen=True)
class FoldResult:
	group_id: str
	rat_id: int | None
	n_test: int
	n_pos_test: int
	auc: float
	bal_acc: float


def eval_leave_one_group_out(
	feats: list[FeaturesOut],
	*,
	reg: float = 1e-3,
) -> list[FoldResult]:
	"""Leave-one-group-out evaluation where each FeaturesOut is one group/rat."""
	if len(feats) < 2:
		raise ValueError("need >=2 groups for leave-one-out")
	res: list[FoldResult] = []
	for k in range(len(feats)):
		test = feats[k]
		train_list = feats[:k] + feats[k + 1 :]
		X_train = np.concatenate([f.X_summary for f in train_list], axis=0)
		y_train = np.concatenate([f.y for f in train_list], axis=0)
		X_test = np.asarray(test.X_summary, dtype=float)
		y_test = np.asarray(test.y, dtype=int)

		mu, sd = _standardize_fit(X_train)
		Xtr = _standardize_apply(X_train, mu, sd)
		Xte = _standardize_apply(X_test, mu, sd)

		w, b = _fit_lda_binary_local(Xtr, y_train, reg=float(reg))
		scores = (Xte @ w + float(b)).astype(float)
		auc = auc_roc(y_test, scores)
		yhat = (scores > 0).astype(int)
		bal = balanced_accuracy(y_test, yhat)
		res.append(
			FoldResult(
				group_id=str(test.group_id),
				rat_id=test.rat_id,
				n_test=int(y_test.size),
				n_pos_test=int(np.sum(y_test > 0)),
				auc=float(auc),
				bal_acc=float(bal),
			)
		)
	return res


def _kfold_indices(y: np.ndarray, n_splits: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
	y = np.asarray(y, dtype=int).ravel()
	rng = np.random.default_rng(int(seed))
	idx1 = np.where(y > 0)[0]
	idx0 = np.where(y <= 0)[0]
	if idx1.size < 2 or idx0.size < 2:
		raise ValueError("need >=2 samples per class")
	rng.shuffle(idx1)
	rng.shuffle(idx0)
	folds1 = np.array_split(idx1, int(n_splits))
	folds0 = np.array_split(idx0, int(n_splits))
	all_idx = np.arange(y.size, dtype=int)
	out: list[tuple[np.ndarray, np.ndarray]] = []
	for k in range(int(n_splits)):
		test_idx = np.concatenate([folds1[k], folds0[k]]).astype(int)
		mask = np.ones((y.size,), dtype=bool)
		mask[test_idx] = False
		train_idx = all_idx[mask]
		out.append((train_idx.astype(int), test_idx.astype(int)))
	return out


def eval_within_group_kfold(
	f: FeaturesOut,
	*,
	n_splits: int,
	seed: int,
	reg: float,
) -> list[FoldResult]:
	folds = _kfold_indices(f.y, int(n_splits), int(seed))
	res: list[FoldResult] = []
	for (tr, te) in folds:
		X_train = f.X_summary[tr]
		y_train = f.y[tr]
		X_test = f.X_summary[te]
		y_test = f.y[te]
		mu, sd = _standardize_fit(X_train)
		Xtr = _standardize_apply(X_train, mu, sd)
		Xte = _standardize_apply(X_test, mu, sd)
		w, b = _fit_lda_binary_local(Xtr, y_train, reg=float(reg))
		scores = (Xte @ w + float(b)).astype(float)
		auc = auc_roc(y_test, scores)
		yhat = (scores > 0).astype(int)
		bal = balanced_accuracy(y_test, yhat)
		res.append(
			FoldResult(
				group_id=str(f.group_id),
				rat_id=f.rat_id,
				n_test=int(y_test.size),
				n_pos_test=int(np.sum(y_test > 0)),
				auc=float(auc),
				bal_acc=float(bal),
			)
		)
	return res


def feature_ablation_importance(
	feats: list[FeaturesOut],
	*,
	reg: float,
) -> list[tuple[str, float]]:
	"""Return (feature_name, mean_auc_drop) for leave-one-feature-out ablations."""
	if not feats:
		return []
	feat_names = feats[0].feat_names
	base = eval_leave_one_group_out(feats, reg=float(reg))
	base_auc = float(np.nanmean([r.auc for r in base]))

	drops: list[tuple[str, float]] = []
	for j, name in enumerate(feat_names):
		feats2: list[FeaturesOut] = []
		for f in feats:
			X = np.delete(f.X_summary, j, axis=1)
			names2 = [n for ii, n in enumerate(f.feat_names) if ii != j]
			feats2.append(
				FeaturesOut(
					X_summary=X,
					feat_names=names2,
					y=f.y,
					t_sec=f.t_sec,
					group_id=f.group_id,
					rat_id=f.rat_id,
					npz_path=f.npz_path,
				)
			)
		rr = eval_leave_one_group_out(feats2, reg=float(reg))
		auc2 = float(np.nanmean([r.auc for r in rr]))
		drops.append((str(name), float(base_auc - auc2)))
	drops.sort(key=lambda x: (-x[1], x[0]))
	return drops


# ------------------------------ CLI ------------------------------


def _write_fold_csv(path: Path, rows: list[FoldResult]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", newline="") as f:
		w = csv.writer(f)
		w.writerow(["group_id", "rat_id", "n_test", "n_pos_test", "auc", "bal_acc"])
		for r in rows:
			w.writerow([r.group_id, r.rat_id, r.n_test, r.n_pos_test, f"{r.auc:.6f}", f"{r.bal_acc:.6f}"])


def _write_ablation_csv(path: Path, rows: list[tuple[str, float]]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with path.open("w", newline="") as f:
		w = csv.writer(f)
		w.writerow(["feature", "mean_auc_drop"])
		for (name, drop) in rows:
			w.writerow([name, f"{drop:.6f}"])


def main(argv: list[str] | None = None) -> None:
	ap = argparse.ArgumentParser(description="latentDL: invariant trajectory features + LORO baseline")
	ap.add_argument(
		"npz",
		nargs="*",
		help="One or more *_latents.npz paths OR glob patterns (quotes recommended on Windows)",
	)
	ap.add_argument(
		"--npz-glob",
		action="append",
		default=[],
		help="Additional glob pattern(s) for NPZs (can be repeated)",
	)
	ap.add_argument("--tmin", type=float, default=None, help="Optional time slice start (sec)")
	ap.add_argument("--tmax", type=float, default=None, help="Optional time slice end (sec)")
	ap.add_argument("--baseline-tmax", type=float, default=0.0, help="Baseline window end time (sec)")
	ap.add_argument("--post-tmin", type=float, default=0.0, help="Post window start time (sec) for summaries")
	ap.add_argument("--flatness-win-bins", type=int, default=11, help="Window (bins) for flatness(t) channel")
	ap.add_argument("--dims-mode", choices=["ard_top3", "manual"], default="ard_top3")
	ap.add_argument("--dims", default="0,1,2", help="Manual dims if --dims-mode manual")
	ap.add_argument("--reg", type=float, default=1e-3, help="LDA diagonal regularization")
	ap.add_argument("--seed", type=int, default=0)
	ap.add_argument("--out-dir", default="csv_out/latent_dl", help="Output directory")
	ap.add_argument("--run-id", default=None, help="Optional run id subfolder (default: auto)")
	ap.add_argument("--within-only", action="store_true", help="If set, run within-file K-fold instead of LORO")
	ap.add_argument("--kfold", type=int, default=5, help="K folds for within-only")
	ap.add_argument("--ablation", action="store_true", help="Compute leave-one-feature-out importance")
	ap.add_argument(
		"--channels",
		default="distance,speed,accel,curvature,turn_angle,flatness",
		help=f"Comma-separated time-series channels. Known: {','.join(sorted(CHANNELS.keys()))}",
	)
	ap.add_argument("--plots", action="store_true", help="Write per-channel mean curves (press vs no-press)")
	ap.add_argument("--window-decode", action="store_true", help="Run sliding-window decoding on time-series channels")
	ap.add_argument("--win-len-bins", type=int, default=11, help="Window length (bins) for sliding-window decode")
	ap.add_argument("--win-step-bins", type=int, default=1, help="Window step (bins) for sliding-window decode")
	ap.add_argument("--win-agg", choices=["mean", "max"], default="mean", help="Aggregation within each window")
	args = ap.parse_args(argv)

	npz_list = _as_path_list(list(args.npz) + list(args.npz_glob))
	if not npz_list:
		raise SystemExit("No NPZ files found. Provide paths or --npz-glob patterns.")

	# Build per-file features.
	feat_cfg = FeatureConfig(
		tmin=(float(args.tmin) if args.tmin is not None else None),
		tmax=(float(args.tmax) if args.tmax is not None else None),
		baseline_tmax=float(args.baseline_tmax),
		post_tmin=float(args.post_tmin),
		flatness_win_bins=int(args.flatness_win_bins),
	)
	chan_names = [c.strip() for c in str(args.channels).split(",") if c.strip()]

	feats: list[FeaturesOut] = []
	chs: list[ChannelsOut] = []
	for p in npz_list:
		ds = load_latents_npz(p)
		validate_dataset(ds)
		dims = _choose_dims(ds, mode=str(args.dims_mode), manual=str(args.dims))
		gid = p.stem
		feats.append(
			compute_invariant_summary_features(
				ds,
				cfg=feat_cfg,
				dims=dims,
				group_id=str(gid),
				npz_path=Path(p),
			)
		)
		chs.append(
			compute_invariant_time_series_channels(
				ds,
				cfg=feat_cfg,
				dims=dims,
				group_id=str(gid),
				npz_path=Path(p),
				channels=chan_names,
			)
		)

	# Output folder.
	out_dir = Path(str(args.out_dir))
	run_id = str(args.run_id).strip() if args.run_id is not None else ""
	if not run_id:
		run_id = f"run_seed{int(args.seed)}_{len(feats)}rats"
	run_dir = out_dir / run_id
	run_dir.mkdir(parents=True, exist_ok=True)

	# Run evaluation.
	if bool(args.within_only) or len(feats) == 1:
		f0 = feats[0]
		rows = eval_within_group_kfold(f0, n_splits=int(args.kfold), seed=int(args.seed), reg=float(args.reg))
		mean_auc = float(np.nanmean([r.auc for r in rows]))
		print(f"Within-group K-fold: k={int(args.kfold)}  mean_auc={mean_auc:.4f}  group={f0.group_id}")
		_write_fold_csv(run_dir / "within_kfold.csv", rows)
		if bool(args.window_decode):
			# Window decode within the (single) group.
			pts = decode_fixed_window_curve_within_group(
				chs[0],
				win_len_bins=int(args.win_len_bins),
				step_bins=int(args.win_step_bins),
				n_splits=int(args.kfold),
				seed=int(args.seed),
				reg=float(args.reg),
				agg=str(args.win_agg),
			)
			# Write CSV
			p_csv = run_dir / "within_window_curve.csv"
			with p_csv.open("w", newline="") as f:
				w = csv.writer(f)
				w.writerow(["i0", "i1", "t0", "t1", "auc", "bal_acc"])
				for q in pts:
					w.writerow([q.i0, q.i1, f"{q.t0:.6f}", f"{q.t1:.6f}", f"{q.auc:.6f}", f"{q.bal_acc:.6f}"])
			print(f"Wrote window curve: {p_csv}")
		if bool(args.plots):
			plot_channels_mean_curves(chs[0], out_dir=(run_dir / "plots" / chs[0].group_id))
		return

	rows = eval_leave_one_group_out(feats, reg=float(args.reg))
	aucs = [r.auc for r in rows]
	mean_auc = float(np.nanmean(aucs))
	std_auc = float(np.nanstd(aucs))
	print(f"Leave-one-group-out: n_groups={len(feats)}  mean_auc={mean_auc:.4f} ± {std_auc:.4f}")
	for r in rows:
		rid = "?" if r.rat_id is None else str(r.rat_id)
		print(f"  {r.group_id} (rat={rid}): auc={r.auc:.4f}  bal_acc={r.bal_acc:.4f}  n={r.n_test}")

	_write_fold_csv(run_dir / "loro_folds.csv", rows)

	if bool(args.ablation):
		drops = feature_ablation_importance(feats, reg=float(args.reg))
		print("Top ablations (mean AUROC drop):")
		for name, drop in drops[:10]:
			print(f"  {name}: {drop:+.4f}")
		_write_ablation_csv(run_dir / "ablation_importance.csv", drops)

	if bool(args.window_decode):
		curves = decode_fixed_window_curve_loro(
			chs,
			win_len_bins=int(args.win_len_bins),
			step_bins=int(args.win_step_bins),
			reg=float(args.reg),
			agg=str(args.win_agg),
		)
		# Write per-group curves + pooled mean.
		all_keys = sorted(curves.keys())
		p_csv = run_dir / "loro_window_curves.csv"
		with p_csv.open("w", newline="") as f:
			w = csv.writer(f)
			w.writerow(["group_id", "i0", "i1", "t0", "t1", "auc", "bal_acc"])
			for gid in all_keys:
				for q in curves[gid]:
					w.writerow([gid, q.i0, q.i1, f"{q.t0:.6f}", f"{q.t1:.6f}", f"{q.auc:.6f}", f"{q.bal_acc:.6f}"])
		print(f"Wrote LORO window curves: {p_csv}")

	if bool(args.plots):
		plots_dir = run_dir / "plots"
		for c in chs:
			plot_channels_mean_curves(c, out_dir=(plots_dir / c.group_id))


if __name__ == "__main__":
	main()

