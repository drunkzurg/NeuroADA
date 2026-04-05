"""Inspect exported bGPFA latents (inspector + minimal decoder).

This script loads a single `*_bgpfa_latents.npz` export from `bgpfaRangeTrial.py`
and provides an interactive 3D widget for exploring the latent cloud.

It contains a minimal, dependency-free linear decoder for press vs no-press
that can be invoked via CLI flags.

Mode naming:
- MODE="inspect" is the canonical viewer/inspector mode.
- MODE="view_model" is kept as a backwards-compatible alias.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


MODE: Literal["inspect", "view_model", "decode", "other"] = "inspect"
NPZ_PATH: str | None = None


# -------------------- Minimal linear decoding --------------------


def _stratified_kfold_indices(y: np.ndarray, n_splits: int, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
	"""Return list of (train_idx, test_idx) for stratified K-fold.

	No sklearn dependency; designed for binary labels.
	"""
	y = np.asarray(y).astype(int).ravel()
	if y.ndim != 1:
		raise ValueError("y must be 1D")
	if n_splits < 2:
		raise ValueError("n_splits must be >=2")
	idx1 = np.where(y > 0)[0]
	idx0 = np.where(y <= 0)[0]
	if idx1.size < 2 or idx0.size < 2:
		raise ValueError("need >=2 samples per class for CV")
	rng.shuffle(idx1)
	rng.shuffle(idx0)
	folds1 = np.array_split(idx1, int(n_splits))
	folds0 = np.array_split(idx0, int(n_splits))
	folds: list[tuple[np.ndarray, np.ndarray]] = []
	all_idx = np.arange(y.size, dtype=int)
	for k in range(int(n_splits)):
		test_idx = np.concatenate([folds1[k], folds0[k]]).astype(int)
		mask = np.ones((y.size,), dtype=bool)
		mask[test_idx] = False
		train_idx = all_idx[mask]
		folds.append((train_idx.astype(int), test_idx.astype(int)))
	return folds


def _fit_lda_binary(
	X: np.ndarray,
	y: np.ndarray,
	*,
	reg: float = 1e-6,
	prior: Literal["empirical", "equal"] = "empirical",
) -> tuple[np.ndarray, float]:
	"""Fit a regularized 2-class LDA (linear decision boundary).

	Returns (w, b) for decision function f(x)=w^T x + b.
	"""
	X = np.asarray(X, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	if X.ndim != 2:
		raise ValueError("X must be 2D")
	if X.shape[0] != y.size:
		raise ValueError("X rows must match y")
	cls1 = y > 0
	cls0 = ~cls1
	if int(np.sum(cls1)) < 2 or int(np.sum(cls0)) < 2:
		raise ValueError("need >=2 samples per class")
	mu1 = X[cls1].mean(axis=0)
	mu0 = X[cls0].mean(axis=0)
	X1c = X[cls1] - mu1
	X0c = X[cls0] - mu0
	# Pooled covariance (ML); add diagonal regularization for stability.
	S = (X1c.T @ X1c + X0c.T @ X0c) / float(max(X.shape[0] - 2, 1))
	S = S + float(reg) * np.eye(int(X.shape[1]), dtype=float)
	try:
		w = np.linalg.solve(S, (mu1 - mu0))
	except np.linalg.LinAlgError:
		w = np.linalg.pinv(S) @ (mu1 - mu0)
	# Intercept includes a log-prior term.
	# - empirical: shifts boundary toward majority class (standard Bayes rule)
	# - equal: visualization-friendly midplane between class Gaussians
	if str(prior).lower() == "equal":
		pi1 = 0.5
		pi0 = 0.5
	else:
		pi1 = float(np.mean(cls1))
		pi0 = float(np.mean(cls0))
	pi1 = max(pi1, 1e-12)
	pi0 = max(pi0, 1e-12)
	b = -0.5 * float((mu1 + mu0) @ w) + float(np.log(pi1 / pi0))
	return w.astype(float), float(b)


def _predict_linear(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
	X = np.asarray(X, dtype=float)
	w = np.asarray(w, dtype=float).ravel()
	s = X @ w + float(b)
	return (s > 0).astype(int)


def decode_press_over_time(
	lat_mu: np.ndarray,
	*,
	y: np.ndarray,
	dims: np.ndarray,
	t_sec: np.ndarray,
	n_splits: int = 5,
	n_shuffles: int = 50,
	reg: float = 1e-6,
	random_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Decode press/no-press at each time bin using a linear LDA classifier.

	Returns
	-------
	A : (T,) cross-validated accuracy
	A_shuf : (T,) mean shuffled-label cross-validated accuracy
	deltaA : (T,) A - A_shuf
	"""
	lat_mu = np.asarray(lat_mu, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	dims = np.asarray(dims, dtype=int).ravel()
	if lat_mu.ndim != 3:
		raise ValueError("lat_mu must be (n_trials, T, d_lat)")
	n_trials, T, d_lat = (int(lat_mu.shape[0]), int(lat_mu.shape[1]), int(lat_mu.shape[2]))
	if y.size != n_trials:
		raise ValueError("y must match n_trials")
	if dims.size != 3:
		raise ValueError("dims must have 3 entries")
	if np.any(dims < 0) or np.any(dims >= d_lat):
		raise ValueError("dims out of range")
	if int(np.asarray(t_sec).size) != T:
		# allow mismatch; decoding is still defined per-bin
		pass

	rng = np.random.default_rng(int(random_seed))
	# Build a single stratified CV split to reuse across time bins.
	folds = _stratified_kfold_indices(y, int(n_splits), rng)

	A = np.zeros((T,), dtype=float)
	A_shuf = np.zeros((T,), dtype=float)
	for t in range(int(T)):
		X_t = lat_mu[:, t, dims]
		# CV accuracy
		acc = []
		for tr, te in folds:
			w, b = _fit_lda_binary(X_t[tr], y[tr], reg=float(reg), prior="empirical")
			pred = _predict_linear(X_t[te], w, b)
			acc.append(float(np.mean(pred == y[te])))
		A[t] = float(np.mean(acc))

		# Shuffled-label baseline (same folds, refit classifier each shuffle)
		acc_sh = []
		for _ in range(int(max(1, n_shuffles))):
			y_sh = rng.permutation(y)
			acc_k = []
			for tr, te in folds:
				w, b = _fit_lda_binary(X_t[tr], y_sh[tr], reg=float(reg), prior="empirical")
				pred = _predict_linear(X_t[te], w, b)
				acc_k.append(float(np.mean(pred == y_sh[te])))
			acc_sh.append(float(np.mean(acc_k)))
		A_shuf[t] = float(np.mean(acc_sh))

	deltaA = A - A_shuf
	return A, A_shuf, deltaA


def decode_press_window_search(
	lat_mu: np.ndarray,
	*,
	y: np.ndarray,
	dims: np.ndarray,
	t_sec: np.ndarray,
	window_bins: int = 5,
	step_bins: int = 1,
	n_splits: int = 5,
	n_shuffles: int = 50,
	reg: float = 1e-6,
	random_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""Search over sliding windows to find the best decoding window.

	Each window uses features X_w = mean_t(lat_mu[:, t0:t1, dims]) which yields
	one 3D point per trial.

	Returns
	-------
	win_t0 : (W,) start times (s)
	win_t1 : (W,) end times (s)
	win_tc : (W,) center times (s)
	A_win : (W,) CV accuracy per window
	A_shuf_win : (W,) mean shuffled-label CV accuracy per window
	deltaA_win : (W,) A_win - A_shuf_win
	"""
	lat_mu = np.asarray(lat_mu, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	dims = np.asarray(dims, dtype=int).ravel()
	tt = np.asarray(t_sec, dtype=float).ravel()
	if lat_mu.ndim != 3:
		raise ValueError("lat_mu must be (n_trials, T, d_lat)")
	n_trials, T, d_lat = (int(lat_mu.shape[0]), int(lat_mu.shape[1]), int(lat_mu.shape[2]))
	if y.size != n_trials:
		raise ValueError("y must match n_trials")
	if dims.size != 3:
		raise ValueError("dims must have 3 entries")
	if np.any(dims < 0) or np.any(dims >= d_lat):
		raise ValueError("dims out of range")
	if int(tt.size) != int(T):
		# fall back to bin index if time axis is missing
		tt = np.arange(T, dtype=float)
	window_bins = int(max(1, window_bins))
	step_bins = int(max(1, step_bins))
	if window_bins > T:
		window_bins = int(T)

	rng = np.random.default_rng(int(random_seed))
	folds = _stratified_kfold_indices(y, int(n_splits), rng)

	starts = list(range(0, int(T) - int(window_bins) + 1, int(step_bins)))
	if not starts:
		starts = [0]

	A_win = np.zeros((len(starts),), dtype=float)
	A_shuf_win = np.zeros((len(starts),), dtype=float)
	win_t0 = np.zeros((len(starts),), dtype=float)
	win_t1 = np.zeros((len(starts),), dtype=float)
	win_tc = np.zeros((len(starts),), dtype=float)

	for i, t0 in enumerate(starts):
		t1 = int(t0 + window_bins)
		Xw = np.mean(lat_mu[:, t0:t1, dims], axis=1)
		acc = []
		for tr, te in folds:
			w, b = _fit_lda_binary(Xw[tr], y[tr], reg=float(reg), prior="empirical")
			pred = _predict_linear(Xw[te], w, b)
			acc.append(float(np.mean(pred == y[te])))
		A_win[i] = float(np.mean(acc))

		acc_sh = []
		for _ in range(int(max(1, n_shuffles))):
			y_sh = rng.permutation(y)
			acc_k = []
			for tr, te in folds:
				w, b = _fit_lda_binary(Xw[tr], y_sh[tr], reg=float(reg), prior="empirical")
				pred = _predict_linear(Xw[te], w, b)
				acc_k.append(float(np.mean(pred == y_sh[te])))
			acc_sh.append(float(np.mean(acc_k)))
		A_shuf_win[i] = float(np.mean(acc_sh))

		win_t0[i] = float(tt[int(t0)])
		win_t1[i] = float(tt[int(t1 - 1)])
		win_tc[i] = float(tt[int(t0 + (window_bins - 1) // 2)])

	deltaA_win = A_win - A_shuf_win
	return win_t0, win_t1, win_tc, A_win, A_shuf_win, deltaA_win


def decode_press_window_search_variable(
	lat_mu: np.ndarray,
	*,
	y: np.ndarray,
	dims: np.ndarray,
	t_sec: np.ndarray,
	min_window_bins: int = 3,
	max_window_bins: int = 15,
	n_splits: int = 5,
	n_shuffles: int = 50,
	reg: float = 1e-6,
	random_seed: int = 0,
	start_step_bins: int = 1,
	len_step_bins: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""Search over windows where BOTH edges can move (t0/t1), with variable length.

	We enumerate candidate windows by (t0, length) where:
	- length in [min_window_bins, max_window_bins]
	- t1 = t0 + length

	Each window uses features X_w = mean_t(lat_mu[:, t0:t1, dims]) (one point per trial).

	Returns
	-------
	win_t0 : (W,)
	win_t1 : (W,)
	win_tc : (W,)
	win_len_bins : (W,) window length in bins
	A_win : (W,)
	A_shuf_win : (W,)
	deltaA_win : (W,)
	"""
	lat_mu = np.asarray(lat_mu, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	dims = np.asarray(dims, dtype=int).ravel()
	tt = np.asarray(t_sec, dtype=float).ravel()
	if lat_mu.ndim != 3:
		raise ValueError("lat_mu must be (n_trials, T, d_lat)")
	n_trials, T, d_lat = (int(lat_mu.shape[0]), int(lat_mu.shape[1]), int(lat_mu.shape[2]))
	if y.size != n_trials:
		raise ValueError("y must match n_trials")
	if dims.size != 3:
		raise ValueError("dims must have 3 entries")
	if np.any(dims < 0) or np.any(dims >= d_lat):
		raise ValueError("dims out of range")
	if int(tt.size) != int(T):
		# fall back to bin index if time axis is missing
		tt = np.arange(T, dtype=float)

	min_window_bins = int(max(1, min_window_bins))
	max_window_bins = int(max(min_window_bins, max_window_bins))
	max_window_bins = int(min(max_window_bins, T))
	start_step_bins = int(max(1, start_step_bins))
	len_step_bins = int(max(1, len_step_bins))

	rng = np.random.default_rng(int(random_seed))
	folds = _stratified_kfold_indices(y, int(n_splits), rng)

	# Enumerate windows.
	windows: list[tuple[int, int]] = []
	for L in range(int(min_window_bins), int(max_window_bins) + 1, int(len_step_bins)):
		for t0 in range(0, int(T) - int(L) + 1, int(start_step_bins)):
			windows.append((int(t0), int(t0 + L)))
	if not windows:
		windows = [(0, int(T))]

	W = int(len(windows))
	win_t0 = np.zeros((W,), dtype=float)
	win_t1 = np.zeros((W,), dtype=float)
	win_tc = np.zeros((W,), dtype=float)
	win_len = np.zeros((W,), dtype=int)
	A_win = np.zeros((W,), dtype=float)
	A_shuf_win = np.zeros((W,), dtype=float)

	for i, (t0, t1) in enumerate(windows):
		Xw = np.mean(lat_mu[:, t0:t1, dims], axis=1)
		acc = []
		for tr, te in folds:
			w, b = _fit_lda_binary(Xw[tr], y[tr], reg=float(reg), prior="empirical")
			pred = _predict_linear(Xw[te], w, b)
			acc.append(float(np.mean(pred == y[te])))
		A_win[i] = float(np.mean(acc))

		acc_sh = []
		for _ in range(int(max(1, n_shuffles))):
			y_sh = rng.permutation(y)
			acc_k = []
			for tr, te in folds:
				w, b = _fit_lda_binary(Xw[tr], y_sh[tr], reg=float(reg), prior="empirical")
				pred = _predict_linear(Xw[te], w, b)
				acc_k.append(float(np.mean(pred == y_sh[te])))
			acc_sh.append(float(np.mean(acc_k)))
		A_shuf_win[i] = float(np.mean(acc_sh))

		win_t0[i] = float(tt[int(t0)])
		win_t1[i] = float(tt[int(t1 - 1)])
		win_tc[i] = float(tt[int(t0 + (int(t1 - t0) - 1) // 2)])
		win_len[i] = int(t1 - t0)

	deltaA_win = A_win - A_shuf_win
	return win_t0, win_t1, win_tc, win_len.astype(int), A_win, A_shuf_win, deltaA_win


def score_fixed_plane_over_time(
	lat_mu: np.ndarray,
	*,
	y: np.ndarray,
	dims: np.ndarray,
	w: np.ndarray,
	b: float,
	n_shuffles: int = 200,
	random_seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	"""Score a fixed linear plane across all time bins.

	The plane (w,b) is treated as fixed; we report accuracy at each time bin.
	A_shuf is computed by permuting labels while holding predictions fixed.
	"""
	lat_mu = np.asarray(lat_mu, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	dims = np.asarray(dims, dtype=int).ravel()
	w = np.asarray(w, dtype=float).ravel()
	if lat_mu.ndim != 3:
		raise ValueError("lat_mu must be (n_trials, T, d_lat)")
	n_trials, T, d_lat = (int(lat_mu.shape[0]), int(lat_mu.shape[1]), int(lat_mu.shape[2]))
	if y.size != n_trials:
		raise ValueError("y must match n_trials")
	if dims.size != 3:
		raise ValueError("dims must have 3 entries")
	if np.any(dims < 0) or np.any(dims >= d_lat):
		raise ValueError("dims out of range")
	if w.size != 3:
		raise ValueError("w must be 3D")

	rng = np.random.default_rng(int(random_seed))
	A = np.zeros((T,), dtype=float)
	A_shuf = np.zeros((T,), dtype=float)
	for t in range(int(T)):
		X_t = np.asarray(lat_mu[:, t, dims], dtype=float)
		pred = _predict_linear(X_t, w, float(b))
		A[t] = float(np.mean(pred == y))
		acc_sh = []
		for _ in range(int(max(1, n_shuffles))):
			y_sh = rng.permutation(y)
			acc_sh.append(float(np.mean(pred == y_sh)))
		A_shuf[t] = float(np.mean(acc_sh))

	deltaA = A - A_shuf
	return A, A_shuf, deltaA


def plot_window_search_and_fixed_plane(
	*,
	t_sec: np.ndarray,
	win_t0: np.ndarray,
	win_t1: np.ndarray,
	win_tc: np.ndarray,
	deltaA_win: np.ndarray,
	A_fixed: np.ndarray,
	A_shuf_fixed: np.ndarray,
	deltaA_fixed: np.ndarray,
	chosen_t0: float,
	chosen_t1: float,
	title: str,
	out_path: str | Path | None = None,
	show: bool = True,
) -> None:
	import matplotlib.pyplot as plt

	tt = np.asarray(t_sec, dtype=float).ravel()
	win_tc = np.asarray(win_tc, dtype=float).ravel()
	deltaA_win = np.asarray(deltaA_win, dtype=float).ravel()
	A_fixed = np.asarray(A_fixed, dtype=float).ravel()
	A_shuf_fixed = np.asarray(A_shuf_fixed, dtype=float).ravel()
	deltaA_fixed = np.asarray(deltaA_fixed, dtype=float).ravel()

	fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 6.4), sharex=False, constrained_layout=True)

	# Window search summary
	ax1.plot(win_tc, deltaA_win, color="k", linewidth=2.0)
	ax1.axhline(0.0, color="0.7", linewidth=1.0)
	ax1.set_title("window search (CV deltaA)")
	ax1.set_ylabel("deltaA")
	# Indicate chosen window on top as a bar.
	y_top = float(np.nanmax(deltaA_win)) if int(deltaA_win.size) else 0.0
	if not np.isfinite(y_top):
		y_top = 0.0
	ax1.plot([float(chosen_t0), float(chosen_t1)], [y_top, y_top], color="#d53f8c", linewidth=6.0, solid_capstyle="butt")

	# Fixed plane over time
	ax2.plot(tt, deltaA_fixed, color="k", linewidth=2.0, label="deltaA (fixed plane)")
	ax2.plot(tt, A_fixed, color="0.35", linewidth=1.0, label="A")
	ax2.plot(tt, A_shuf_fixed, color="0.65", linewidth=1.0, label="A_shuf")
	ax2.axhline(0.0, color="0.7", linewidth=1.0)
	ax2.axvspan(float(chosen_t0), float(chosen_t1), color="#d53f8c", alpha=0.12, linewidth=0)
	# Top indicator bar inside this axes.
	y2_top = float(np.nanmax(deltaA_fixed)) if int(deltaA_fixed.size) else 0.0
	if not np.isfinite(y2_top):
		y2_top = 0.0
	ax2.plot([float(chosen_t0), float(chosen_t1)], [y2_top, y2_top], color="#d53f8c", linewidth=6.0, solid_capstyle="butt")
	ax2.set_title("best-window plane scored across all time bins")
	ax2.set_xlabel("time (s)")
	ax2.set_ylabel("accuracy")
	ax2.legend(frameon=False)

	fig.suptitle(str(title))
	for ax in (ax1, ax2):
		for s in ("top", "right"):
			ax.spines[s].set_visible(False)

	if out_path is not None:
		p = Path(out_path)
		p.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(p, dpi=220)
		print(f"saved: {p}")
	if bool(show):
		plt.show()
	else:
		plt.close(fig)


def plot_decode_accuracy_vs_time(
	*,
	t_sec: np.ndarray,
	A: np.ndarray,
	A_shuf: np.ndarray,
	deltaA: np.ndarray,
	title: str,
	out_path: str | Path | None = None,
	show: bool = True,
) -> None:
	import matplotlib.pyplot as plt

	tt = np.asarray(t_sec, dtype=float)
	A = np.asarray(A, dtype=float)
	A_shuf = np.asarray(A_shuf, dtype=float)
	deltaA = np.asarray(deltaA, dtype=float)
	if tt.ndim != 1 or A.ndim != 1 or A_shuf.ndim != 1 or deltaA.ndim != 1:
		raise ValueError("inputs must be 1D")

	fig, ax = plt.subplots(figsize=(7.8, 4.4), constrained_layout=True)
	ax.plot(tt, deltaA, color="k", linewidth=2.0, label="deltaA = A - A_shuf")
	ax.plot(tt, A, color="0.35", linewidth=1.2, label="A")
	ax.plot(tt, A_shuf, color="0.65", linewidth=1.2, label="A_shuf")
	ax.axhline(0.0, color="0.7", linewidth=1.0)
	ax.set_xlabel("time (s)")
	ax.set_ylabel("accuracy")
	ax.set_title(str(title))
	ax.legend(frameon=False)
	for s in ("top", "right"):
		ax.spines[s].set_visible(False)
	if out_path is not None:
		p = Path(out_path)
		p.parent.mkdir(parents=True, exist_ok=True)
		fig.savefig(p, dpi=220)
		print(f"saved: {p}")
	if bool(show):
		plt.show()
	else:
		plt.close(fig)


def show_decoder_plane_3d(
	*,
	X: np.ndarray,
	y: np.ndarray,
	w: np.ndarray,
	b: float,
	dims: np.ndarray,
	title: str,
) -> None:
	"""Show a 3D scatter with the linear decision plane."""
	import matplotlib.pyplot as plt

	X = np.asarray(X, dtype=float)
	y = np.asarray(y, dtype=int).ravel()
	w = np.asarray(w, dtype=float).ravel()
	dims = np.asarray(dims, dtype=int).ravel()
	if X.shape[1] != 3 or w.size != 3:
		raise ValueError("X and w must be 3D")

	fig = plt.figure(figsize=(7.6, 5.8))
	ax = fig.add_subplot(111, projection="3d")

	colors = np.where(y > 0, "#2b6cb0", "#d53f8c")
	ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=colors, s=16, alpha=0.55, linewidths=0)

	# Plane: choose the axis with largest |w| to solve for.
	axis = int(np.argmax(np.abs(w)))
	axes_other = [i for i in range(3) if i != axis]
	mins = np.nanmin(X, axis=0)
	maxs = np.nanmax(X, axis=0)
	pad = 0.05 * np.maximum(maxs - mins, 1e-6)
	lims = [(float(mins[i] - pad[i]), float(maxs[i] + pad[i])) for i in range(3)]
	grid_u = np.linspace(lims[axes_other[0]][0], lims[axes_other[0]][1], 18)
	grid_v = np.linspace(lims[axes_other[1]][0], lims[axes_other[1]][1], 18)
	U, V = np.meshgrid(grid_u, grid_v)
	# w0*x0 + w1*x1 + w2*x2 + b = 0
	# Solve for x_axis.
	W_axis = float(w[axis])
	if abs(W_axis) < 1e-12:
		# Degenerate: don't draw plane.
		pass
	else:
		Xplane = np.zeros_like(U)
		if axis == 0:
			# solve for x
			x = (-float(b) - float(w[axes_other[0]]) * U - float(w[axes_other[1]]) * V) / W_axis
			ax.plot_surface(x, U, V, alpha=0.20, color="0.2", linewidth=0, antialiased=True)
		elif axis == 1:
			# solve for y
			yy = (-float(b) - float(w[axes_other[0]]) * U - float(w[axes_other[1]]) * V) / W_axis
			ax.plot_surface(U, yy, V, alpha=0.20, color="0.2", linewidth=0, antialiased=True)
		else:
			# solve for z
			z = (-float(b) - float(w[axes_other[0]]) * U - float(w[axes_other[1]]) * V) / W_axis
			ax.plot_surface(U, V, z, alpha=0.20, color="0.2", linewidth=0, antialiased=True)

	ax.set_xlabel(f"latent {int(dims[0])}")
	ax.set_ylabel(f"latent {int(dims[1])}")
	ax.set_zlabel(f"latent {int(dims[2])}")
	ax.set_xticks([])
	ax.set_yticks([])
	ax.set_zticks([])
	ax.set_title(str(title))
	ax.set_xlim(*lims[0])
	ax.set_ylim(*lims[1])
	ax.set_zlim(*lims[2])
	try:
		ax.set_box_aspect((1, 1, 1))
	except Exception:
		pass
	plt.show()


def _safe_int(x: object, default: int) -> int:
	try:
		return int(x)  # type: ignore[arg-type]
	except Exception:
		return int(default)


def _safe_float(x: object, default: float) -> float:
	try:
		return float(x)  # type: ignore[arg-type]
	except Exception:
		return float(default)


@dataclass(frozen=True)
class LatentsDataset:
	lat_mu: np.ndarray  # (n_trials, n_time, d_lat)
	order: np.ndarray  # (d_fit,) ARD-ranked latent indices
	t_sec: np.ndarray  # (n_time,)
	trial_nums: np.ndarray  # (n_trials,)
	press_mask: np.ndarray  # (n_trials,) bool
	trial_type: np.ndarray | None  # (n_trials,) int; optional
	behavior: np.ndarray | None  # (n_trials,) int; optional
	rat_id: int | None  # optional scalar
	rat_id_trials: np.ndarray | None  # (n_trials,) int; optional
	cell_ids: np.ndarray | None  # (n_cells,) int; optional
	condition: str | None  # optional
	sigma_cells: np.ndarray | None  # (n_cells,) float; optional
	sigma_scale: float | None  # optional scalar
	sigma_within_behavior: bool | None  # optional scalar
	sigma_mode: str | None  # optional
	model_info: dict[str, Any]


def validate_dataset(ds: LatentsDataset) -> None:
	"""Sanity-check that exported tags align with the latent tensor."""
	n_trials = int(ds.lat_mu.shape[0])
	if ds.trial_nums.shape[0] != n_trials:
		raise ValueError("trial_nums length does not match lat_mu n_trials")
	if ds.press_mask.shape[0] != n_trials:
		raise ValueError("press_mask length does not match lat_mu n_trials")
	if ds.trial_type is not None and ds.trial_type.shape[0] != n_trials:
		raise ValueError("trial_type length does not match lat_mu n_trials")
	if ds.behavior is not None and ds.behavior.shape[0] != n_trials:
		raise ValueError("behavior length does not match lat_mu n_trials")
	if ds.rat_id_trials is not None and ds.rat_id_trials.shape[0] != n_trials:
		raise ValueError("rat_id_trials length does not match lat_mu n_trials")
	# cell_ids is per-cell; we can only validate it's 1D if present.
	if ds.cell_ids is not None and ds.cell_ids.ndim != 1:
		raise ValueError("cell_ids must be 1D")
	if ds.sigma_cells is not None and ds.sigma_cells.ndim != 1:
		raise ValueError("sigma_cells must be 1D")
	# Common convention for exports in this repo: lat_mu=(n_trials, T, d_lat)
	if ds.lat_mu.ndim != 3:
		raise ValueError("lat_mu must have shape (n_trials, T, d_lat)")


def load_latents_npz(npz_path: str | Path) -> LatentsDataset:
	npz_path = Path(npz_path)
	if not npz_path.exists():
		raise FileNotFoundError(f"Latents file not found: {npz_path}")
	data = np.load(npz_path, allow_pickle=True)
	lat_mu = np.asarray(data["lat_mu"], dtype=float)
	order = np.asarray(data["order"], dtype=int)
	t_sec = np.asarray(data["t_sec"], dtype=float)
	trial_nums = np.asarray(data["trial_nums"], dtype=int)
	press_mask = np.asarray(data["press_mask"], dtype=bool)
	trial_type = None
	if "trial_type" in data.files:
		trial_type = np.asarray(data["trial_type"], dtype=int)
	behavior = None
	if "behavior" in data.files:
		behavior = np.asarray(data["behavior"], dtype=int)
	rat_id = None
	if "rat_id" in data.files:
		try:
			rat_id = int(np.asarray(data["rat_id"]).item())
		except Exception:
			rat_id = None
	rat_id_trials = None
	if "rat_id_trials" in data.files:
		rat_id_trials = np.asarray(data["rat_id_trials"], dtype=int)
	cell_ids = None
	if "cell_ids" in data.files:
		cell_ids = np.asarray(data["cell_ids"], dtype=int)
	condition = None
	if "condition" in data.files:
		try:
			condition = str(data["condition"].item())
		except Exception:
			condition = None
	sigma_cells = None
	if "sigma_cells" in data.files:
		sigma_cells = np.asarray(data["sigma_cells"], dtype=float)
	# Backward-compat: older exports might have stored only a derived vector.
	if sigma_cells is None and "sigma_cells_scaled" in data.files:
		try:
			sigma_cells_scaled = np.asarray(data["sigma_cells_scaled"], dtype=float)
			# If we also have sigma_scale, invert it to recover the unscaled estimate.
			if "sigma_scale" in data.files:
				try:
					s = float(np.asarray(data["sigma_scale"]).item())
					if np.isfinite(s) and abs(s) > 0:
						sigma_cells = sigma_cells_scaled / s
					else:
						sigma_cells = sigma_cells_scaled
				except Exception:
					sigma_cells = sigma_cells_scaled
			else:
				sigma_cells = sigma_cells_scaled
		except Exception:
			pass
	sigma_scale = None
	if "sigma_scale" in data.files:
		try:
			sigma_scale = float(np.asarray(data["sigma_scale"]).item())
		except Exception:
			sigma_scale = None
	sigma_within_behavior = None
	if "sigma_within_behavior" in data.files:
		try:
			sigma_within_behavior = bool(np.asarray(data["sigma_within_behavior"]).item())
		except Exception:
			sigma_within_behavior = None
	sigma_mode = None
	if "sigma_mode" in data.files:
		try:
			sigma_mode = str(data["sigma_mode"].item())
		except Exception:
			sigma_mode = None
	model_info: dict[str, Any] = {}
	model_info_obj = data.get("model_info", None)
	if model_info_obj is not None:
		# Saved as a 0-d object array containing a dict.
		try:
			model_info = dict(model_info_obj.item())
		except Exception:
			model_info = {}
	else:
		# Fallback for older exports that stored `info_*` keys.
		for k in data.files:
			if k.startswith("info_"):
				try:
					model_info[k.replace("info_", "", 1)] = data[k].item()
				except Exception:
					pass
	return LatentsDataset(
		lat_mu=lat_mu,
		order=order,
		t_sec=t_sec,
		trial_nums=trial_nums,
		press_mask=press_mask,
		trial_type=trial_type,
		behavior=behavior,
		rat_id=rat_id,
		rat_id_trials=rat_id_trials,
		cell_ids=cell_ids,
		condition=condition,
		sigma_cells=sigma_cells,
		sigma_scale=sigma_scale,
		sigma_within_behavior=sigma_within_behavior,
		sigma_mode=sigma_mode,
		model_info=model_info,
	)


def _condition_mean_trajectories(
	lat_mu: np.ndarray,
	*,
	mask_a: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None]:
	"""Return mean trajectories for mask_a vs ~mask_a.

	Outputs have shape (T, d_lat), or None if a group has no trials.
	"""
	mask_a = np.asarray(mask_a, dtype=bool)
	if lat_mu.ndim != 3 or mask_a.ndim != 1 or int(mask_a.size) != int(lat_mu.shape[0]):
		raise ValueError("mask must match lat_mu n_trials")
	mu_a = np.mean(lat_mu[mask_a, ...], axis=0) if int(np.sum(mask_a)) > 0 else None
	mu_b = np.mean(lat_mu[~mask_a, ...], axis=0) if int(np.sum(~mask_a)) > 0 else None
	return mu_a, mu_b


def _get_3d_view_state(ax) -> dict[str, float]:
	state: dict[str, float] = {}
	for key in ("elev", "azim", "roll"):
		if hasattr(ax, key):
			try:
				state[key] = float(getattr(ax, key))
			except Exception:
				pass
	# Matplotlib 3D zoom uses `dist` (deprecated but still widely used).
	if hasattr(ax, "dist"):
		try:
			state["dist"] = float(getattr(ax, "dist"))
		except Exception:
			pass
	return state


def _set_3d_view_state(ax, state: dict[str, float]) -> None:
	try:
		# Newer Matplotlib supports roll.
		ax.view_init(elev=state.get("elev", None), azim=state.get("azim", None), roll=state.get("roll", None))
	except TypeError:
		ax.view_init(elev=state.get("elev", None), azim=state.get("azim", None))
	except Exception:
		pass
	if "dist" in state and hasattr(ax, "dist"):
		try:
			setattr(ax, "dist", state["dist"])
		except Exception:
			pass


def inspect_latent_cloud_widget(ds: LatentsDataset) -> None:
	"""Interactive 3D latent inspector.

	Controls:
	- Select dims: ARD-top3 or manual "0,1,2" (0-based)
	- Filter: time range, trial range, rat id (if multiple), behavior (press/no-press), DS (plus/minus)
	- View: cloud visibility + alpha + coloring mode; mean trajectories by press or DS
	"""
	import matplotlib.pyplot as plt
	from matplotlib.widgets import CheckButtons, RadioButtons, Slider, TextBox

	lat = np.asarray(ds.lat_mu, dtype=float)
	n_trials, T, d_lat = (int(lat.shape[0]), int(lat.shape[1]), int(lat.shape[2]))

	tt = np.asarray(ds.t_sec, dtype=float)
	if tt.size != T:
		# fallback to index if time axis is missing/bad
		tt = np.arange(T, dtype=float)

	trial_nums = np.asarray(ds.trial_nums, dtype=int)
	trial_min0 = int(trial_nums.min())
	trial_max0 = int(trial_nums.max())

	rat_trials = ds.rat_id_trials
	if rat_trials is None:
		rat_trials = np.full((n_trials,), ds.rat_id if ds.rat_id is not None else -1, dtype=int)
	unique_rats = sorted([int(x) for x in np.unique(rat_trials).tolist()])
	rat_default = unique_rats[0] if len(unique_rats) else -1

	# ------- figure layout -------
	fig = plt.figure(figsize=(10.8, 6.6))
	plot_rect = [0.06, 0.10, 0.62, 0.82]
	panel_rect = [0.70, 0.10, 0.28, 0.82]
	ax = fig.add_axes(plot_rect, projection="3d")
	# Dedicated colorbar axes (prevents fig.colorbar from resizing the main 3D axes).
	cbar_rect = [plot_rect[0] + plot_rect[2] + 0.006, plot_rect[1], 0.012, plot_rect[3]]
	ax_cbar = fig.add_axes(cbar_rect)
	ax_cbar.set_visible(False)
	# A dedicated control panel axes (framed) to visually separate params from the 3D view.
	ax_panel = fig.add_axes(panel_rect)
	ax_panel.set_xticks([])
	ax_panel.set_yticks([])
	for sp in ax_panel.spines.values():
		sp.set_visible(True)
	ax_panel.patch.set_alpha(0.0)
	ctrl_left = panel_rect[0] + 0.02

	# widgets
	ax_checks = fig.add_axes([ctrl_left, 0.76, 0.26, 0.16])
	checks = CheckButtons(
		ax_checks,
		labels=["show cloud", "show mean traj", "traj color=time"],
		actives=[True, True, True],
	)

	ax_cloud_color = fig.add_axes([ctrl_left, 0.60, 0.26, 0.14])
	cloud_color = RadioButtons(
		ax_cloud_color,
		labels=[
			"cloud: gray",
			"cloud: time",
			"cloud: trial",
			"cloud: behavior",
			"cloud: DS",
			"cloud: rat",
			"cloud: condition",
		],
		active=0,
	)

	ax_group = fig.add_axes([ctrl_left, 0.46, 0.26, 0.12])
	group_radio = RadioButtons(ax_group, labels=["traj: press", "traj: DS", "traj: none"], active=0)

	ax_dims_mode = fig.add_axes([ctrl_left, 0.36, 0.26, 0.09])
	dims_mode = RadioButtons(ax_dims_mode, labels=["dims: ARD top3", "dims: manual"], active=0)

	ax_dims_box = fig.add_axes([ctrl_left, 0.31, 0.26, 0.045])
	dims_box = TextBox(ax_dims_box, "manual dims (0-based)", initial="0,1,2")

	ax_tmin = fig.add_axes([0.10, 0.03, 0.55, 0.025])
	s_tmin = Slider(ax_tmin, "tmin", float(tt.min()), float(tt.max()), valinit=float(tt.min()))
	ax_tmax = fig.add_axes([0.10, 0.00, 0.55, 0.025])
	s_tmax = Slider(ax_tmax, "tmax", float(tt.min()), float(tt.max()), valinit=float(tt.max()))

	ax_trial_lo = fig.add_axes([ctrl_left, 0.25, 0.26, 0.03])
	s_trial_lo = Slider(ax_trial_lo, "trial min", float(trial_min0), float(trial_max0), valinit=float(trial_min0))
	ax_trial_hi = fig.add_axes([ctrl_left, 0.21, 0.26, 0.03])
	s_trial_hi = Slider(ax_trial_hi, "trial max", float(trial_min0), float(trial_max0), valinit=float(trial_max0))

	ax_alpha = fig.add_axes([ctrl_left, 0.17, 0.26, 0.03])
	s_alpha = Slider(ax_alpha, "cloud alpha", 0.02, 1.0, valinit=0.22)

	ax_stride = fig.add_axes([ctrl_left, 0.13, 0.26, 0.03])
	s_stride = Slider(ax_stride, "stride", 1.0, 30.0, valinit=5.0, valstep=1.0)

	ax_beh = fig.add_axes([ctrl_left, 0.04, 0.13, 0.08])
	beh_filter = RadioButtons(ax_beh, labels=["beh: both", "beh: press", "beh: no"], active=0)

	ax_ds = fig.add_axes([ctrl_left + 0.13, 0.04, 0.13, 0.08])
	ds_filter = RadioButtons(ax_ds, labels=["DS: both", "DS:+", "DS:-"], active=0)

	# rat selector: only meaningful if multi-rat
	ax_rat = fig.add_axes([ctrl_left, 0.00, 0.26, 0.035])
	rat_labels = [f"rat {r}" for r in unique_rats] if len(unique_rats) else ["rat -1"]
	rat_radio = RadioButtons(ax_rat, labels=rat_labels, active=0)
	if len(unique_rats) <= 1:
		ax_rat.set_visible(False)

	cloud_sc = None
	traj_artists: list[object] = []
	cb = None
	in_redraw = {"busy": False}
	last_changed = {"trial": "lo"}

	def _parse_dims_manual(text: str) -> np.ndarray:
		parts = [p.strip() for p in str(text).split(",") if p.strip()]
		idx = []
		for p in parts[:3]:
			try:
				idx.append(int(p))
			except Exception:
				pass
		if len(idx) != 3:
			return np.array([0, 1, 2], dtype=int)
		idx = [max(0, min(int(d_lat - 1), int(k))) for k in idx]
		return np.asarray(idx, dtype=int)

	def _get_dims() -> np.ndarray:
		label = str(dims_mode.value_selected)
		if "ARD" in label:
			ordr = np.asarray(ds.order, dtype=int)
			if int(ordr.size) >= 3:
				idx = ordr[:3]
			else:
				idx = np.array([0, 1, 2], dtype=int)
			return np.asarray(idx, dtype=int)
		return _parse_dims_manual(dims_box.text)

	def _selected_rat() -> int:
		if len(unique_rats) <= 1:
			return rat_default
		lab = str(rat_radio.value_selected)
		return _safe_int(lab.replace("rat", "").strip(), rat_default)

	def _clear_traj():
		nonlocal traj_artists
		for a in traj_artists:
			try:
				a.remove()
			except Exception:
				pass
		traj_artists = []

	def _clear_colorbar():
		nonlocal cb
		if cb is not None:
			try:
				cb.remove()
			except Exception:
				pass
			cb = None
		try:
			ax_cbar.cla()
			ax_cbar.set_visible(False)
		except Exception:
			pass

	def _redraw(_evt=None):
		nonlocal cloud_sc, cb
		if bool(in_redraw["busy"]):
			return
		in_redraw["busy"] = True
		try:
			# Preserve camera across UI interactions.
			view_state = _get_3d_view_state(ax)
			# Hard-reset axes position to prevent drift/squeezing from any layout operations.
			try:
				ax.set_position(plot_rect)
			except Exception:
				pass
			# Clear previous artists without clearing the axes (ax.cla() resets 3D view).
			if cloud_sc is not None:
				try:
					cloud_sc.remove()
				except Exception:
					pass
				cloud_sc = None
			leg = ax.get_legend()
			if leg is not None:
				try:
					leg.remove()
				except Exception:
					pass
			_clear_traj()
			_clear_colorbar()
			_set_3d_view_state(ax, view_state)

			idx = _get_dims()
			# Lock axis limits per-dims so filtering does not rescale the view.
			X_all = lat[:, :, idx].reshape(-1, 3)
			mins = np.nanmin(X_all, axis=0)
			maxs = np.nanmax(X_all, axis=0)
			pad = 0.05 * np.maximum(maxs - mins, 1e-6)
			xlim = (float(mins[0] - pad[0]), float(maxs[0] + pad[0]))
			ylim = (float(mins[1] - pad[1]), float(maxs[1] + pad[1]))
			zlim = (float(mins[2] - pad[2]), float(maxs[2] + pad[2]))

			tmin = min(float(s_tmin.val), float(s_tmax.val))
			tmax = max(float(s_tmin.val), float(s_tmax.val))
			# Clamp glitchy trial sliders so min<=max without changing axes.
			trial_lo_raw = int(round(s_trial_lo.val))
			trial_hi_raw = int(round(s_trial_hi.val))
			if trial_lo_raw > trial_hi_raw:
				if str(last_changed.get("trial", "lo")) == "lo":
					trial_hi_raw = trial_lo_raw
					try:
						s_trial_hi.set_val(float(trial_hi_raw))
					except Exception:
						pass
				else:
					trial_lo_raw = trial_hi_raw
					try:
						s_trial_lo.set_val(float(trial_lo_raw))
					except Exception:
						pass
			trial_lo = trial_lo_raw
			trial_hi = trial_hi_raw
			stride = max(1, int(round(s_stride.val)))
			alpha = float(s_alpha.val)
			selected_rat = _selected_rat()

			m_trial = (trial_nums >= int(trial_lo)) & (trial_nums <= int(trial_hi))
			m_rat = (rat_trials == int(selected_rat)) if len(unique_rats) > 1 else np.ones((n_trials,), dtype=bool)
			m_keep_trial = m_trial & m_rat

			# behavior filter
			bf = str(beh_filter.value_selected)
			if "press" in bf:
				m_keep_trial = m_keep_trial & np.asarray(ds.press_mask, dtype=bool)
			elif "no" in bf:
				m_keep_trial = m_keep_trial & (~np.asarray(ds.press_mask, dtype=bool))

			# DS filter
			dsf = str(ds_filter.value_selected)
			if ds.trial_type is not None:
				is_plus = np.asarray(ds.trial_type, dtype=int) > 0
				if "+" in dsf:
					m_keep_trial = m_keep_trial & is_plus
				elif "-" in dsf:
					m_keep_trial = m_keep_trial & (~is_plus)
			m_time = (tt >= float(tmin)) & (tt <= float(tmax))
			if int(np.sum(m_time)) < 2:
				m_time[:] = True

			show_cloud, show_traj, traj_time = checks.get_status()

			# cloud
			cloud_sc = None
			cmode = str(cloud_color.value_selected).split(":", 1)[-1].strip().lower()
			if bool(show_cloud) and int(np.sum(m_keep_trial)) >= 1:
				X = lat[m_keep_trial][:, m_time][:, :, idx].reshape(-1, 3)
				# build per-point time vector
				tsel = tt[m_time]
				t_per = np.tile(tsel, int(np.sum(m_keep_trial)))
				trial_per = np.repeat(trial_nums[m_keep_trial], int(tsel.size))
				beh_per = np.repeat(np.asarray(ds.press_mask, dtype=int)[m_keep_trial], int(tsel.size))
				ds_per = None
				if ds.trial_type is not None:
					ds_per = np.repeat((np.asarray(ds.trial_type, dtype=int) > 0).astype(int)[m_keep_trial], int(tsel.size))
				rat_per = np.repeat(rat_trials[m_keep_trial], int(tsel.size))
				if stride > 1:
					X = X[::stride]
					t_per = t_per[::stride]
					trial_per = trial_per[::stride]
					beh_per = beh_per[::stride]
					if ds_per is not None:
						ds_per = ds_per[::stride]
					rat_per = rat_per[::stride]

				c = None
				cmap = None
				if cmode == "gray":
					cloud_sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c="0.45", s=6, alpha=alpha, linewidths=0)
				elif cmode == "time":
					c = t_per
					cmap = "viridis"
				elif cmode == "trial":
					c = trial_per.astype(float)
					cmap = "viridis"
				elif cmode == "behavior":
					colors = np.where(beh_per > 0, "#2b6cb0", "#d53f8c")
					cloud_sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=colors, s=6, alpha=alpha, linewidths=0)
				elif cmode == "ds":
					if ds_per is None:
						cloud_sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c="0.45", s=6, alpha=alpha, linewidths=0)
					else:
						c = ds_per.astype(float)
						cmap = "tab10"
				elif cmode == "rat":
					c = rat_per.astype(float)
					cmap = "tab20"
				elif cmode == "condition":
					cond = str(ds.condition).lower() if ds.condition is not None else "unknown"
					cond_map = {"control": 0.0, "stress": 1.0, "unknown": 2.0}
					c = np.full((X.shape[0],), float(cond_map.get(cond, 2.0)), dtype=float)
					cmap = "tab10"
				else:
					cloud_sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c="0.45", s=6, alpha=alpha, linewidths=0)

				if cloud_sc is None and c is not None:
					cloud_sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=c, cmap=str(cmap), s=6, alpha=alpha, linewidths=0)

			# trajectories
			sc_for_cbar = cloud_sc if (cloud_sc is not None and cmode == "time") else None
			if bool(show_traj) and int(np.sum(m_keep_trial)) >= 1:
				which = str(group_radio.value_selected)
				if "press" in which:
					mask_a = np.asarray(ds.press_mask, dtype=bool)
					label_a, label_b = "press", "no_press"
					col_a, col_b = "#2b6cb0", "#d53f8c"
				elif "DS" in which and ds.trial_type is not None:
					mask_a = np.asarray(ds.trial_type, dtype=int) > 0
					label_a, label_b = "DS+", "DS-"
					col_a, col_b = "#2f855a", "#b7791f"
				else:
					mask_a = None

				if mask_a is not None:
					# apply trial filter
					mask_a_f = mask_a & m_keep_trial
					mu_a, mu_b = _condition_mean_trajectories(lat, mask_a=mask_a_f)
					for mu, col, lab in [(mu_a, col_a, label_a), (mu_b, col_b, label_b)]:
						if mu is None:
							continue
						m = mu[m_time][:, idx]
						(line,) = ax.plot(m[:, 0], m[:, 1], m[:, 2], color=col, linewidth=1.5, label=lab)
						traj_artists.append(line)
						if bool(traj_time):
							sc = ax.scatter(m[:, 0], m[:, 1], m[:, 2], c=tt[m_time], cmap="viridis", s=18, alpha=0.95, linewidths=0)
							traj_artists.append(sc)
							if sc_for_cbar is None:
								sc_for_cbar = sc

			# colorbar (draw into dedicated axes so the 3D axes never gets resized)
			if sc_for_cbar is not None:
				ax_cbar.set_visible(True)
				cb = fig.colorbar(sc_for_cbar, cax=ax_cbar)
				cb.set_label("time (s)")

			# labels / title
			ax.set_xlabel(f"latent {int(idx[0])}")
			ax.set_ylabel(f"latent {int(idx[1])}")
			ax.set_zlabel(f"latent {int(idx[2])}")
			ax.set_xticks([])
			ax.set_yticks([])
			ax.set_zticks([])
			ax.set_xlim(*xlim)
			ax.set_ylim(*ylim)
			ax.set_zlim(*zlim)
			try:
				ax.set_box_aspect((1, 1, 1))
			except Exception:
				pass

			meta = []
			if ds.rat_id is not None:
				meta.append(f"rat={ds.rat_id}")
			if ds.condition is not None:
				meta.append(f"cond={ds.condition}")
			if ds.sigma_mode is not None:
				meta.append(f"sigma={ds.sigma_mode}")
			meta.append(f"trials {trial_lo}-{trial_hi} (kept {int(np.sum(m_keep_trial))}/{n_trials})")
			meta.append(f"t {tmin:.2f}..{tmax:.2f}")
			ax.set_title(" | ".join(meta))
			if len(ax.lines) > 0:
				ax.legend(frameon=False, loc="upper left")

			fig.canvas.draw_idle()
		finally:
			in_redraw["busy"] = False

	def _on_trial_lo(_val):
		last_changed["trial"] = "lo"
		_redraw()

	def _on_trial_hi(_val):
		last_changed["trial"] = "hi"
		_redraw()

	# connect callbacks
	checks.on_clicked(_redraw)
	cloud_color.on_clicked(_redraw)
	group_radio.on_clicked(_redraw)
	dims_mode.on_clicked(_redraw)
	dims_box.on_submit(lambda _txt: _redraw())
	s_tmin.on_changed(_redraw)
	s_tmax.on_changed(_redraw)
	s_trial_lo.on_changed(_on_trial_lo)
	s_trial_hi.on_changed(_on_trial_hi)
	s_alpha.on_changed(_redraw)
	s_stride.on_changed(_redraw)
	beh_filter.on_clicked(_redraw)
	ds_filter.on_clicked(_redraw)
	rat_radio.on_clicked(_redraw)

	_redraw()
	plt.show()


def show_latent_cloud_widget(ds: LatentsDataset) -> None:
	"""Backward-compatible alias for the inspector widget."""
	inspect_latent_cloud_widget(ds)


def main() -> None:
	import sys

	# Minimal CLI:
	# - No args: inspect latest NPZ under csv_out/bgpfa_range_trial/models
	# - One arg: inspect that NPZ
	# - Add 'press' (or 'decode') anywhere: decode press vs no-press
	# - Optional:
	#   - Variable window (both edges move): winmin=<bins> winmax=<bins> step=<bins> lenstep=<bins>
	#   - Shorthand: win=<bins> means winmin=winmax=<bins>
	#   - Common: shuf=<n> splits=<k> reg=<float>
	argv = [str(a) for a in sys.argv[1:]]
	cli_npz: str | None = None
	for a in argv:
		if a.lower().endswith(".npz"):
			cli_npz = a
			break
	decode_press = any(str(a).strip().lower() == "press" for a in argv)
	decode_mode = any(str(a).strip().lower() == "decode" for a in argv) or bool(decode_press)

	def _cli_kv_int(key: str, default: int) -> int:
		k = str(key).strip().lower()
		for a in argv:
			s = str(a).strip()
			if "=" in s:
				kk, vv = s.split("=", 1)
				if str(kk).strip().lower() == k:
					return _safe_int(vv, default)
			if s.lower().startswith(k + ":"):
				return _safe_int(s.split(":", 1)[-1], default)
		return int(default)

	def _cli_kv_float(key: str, default: float) -> float:
		k = str(key).strip().lower()
		for a in argv:
			s = str(a).strip()
			if "=" in s:
				kk, vv = s.split("=", 1)
				if str(kk).strip().lower() == k:
					return _safe_float(vv, default)
			if s.lower().startswith(k + ":"):
				return _safe_float(s.split(":", 1)[-1], default)
		return float(default)

	if NPZ_PATH is None:
		base = Path("csv_out") / "bgpfa_range_trial" / "models"
		candidates = sorted(base.glob("*_bgpfa_latents.npz"), key=lambda p: p.stat().st_mtime)
		if not candidates:
			raise FileNotFoundError(
				"No '*_bgpfa_latents.npz' found under csv_out/bgpfa_range_trial/. "
				"Run bgpfaRangeTrial.py with EXPORT_BGPFA_LATENTS=True to generate one."
			)
		npz_path = Path(cli_npz) if cli_npz is not None else candidates[-1]
	else:
		npz_path = Path(cli_npz) if cli_npz is not None else Path(NPZ_PATH)

	ds = load_latents_npz(npz_path)
	validate_dataset(ds)
	trial_min = int(np.min(ds.trial_nums))
	trial_max = int(np.max(ds.trial_nums))
	print(f"Loaded: {npz_path}")
	print(f"Trials in file: {trial_min}-{trial_max} (n_trials={int(ds.trial_nums.size)})")
	if decode_mode or MODE == "decode":
		if not bool(decode_press):
			raise ValueError("Decode mode requires 'press' flag (press vs no-press)")
		# Decode using ARD top-3 dims.
		ordr = np.asarray(ds.order, dtype=int)
		dims = ordr[:3] if int(ordr.size) >= 3 else np.array([0, 1, 2], dtype=int)
		y = np.asarray(ds.press_mask, dtype=int)
		win_bins = _cli_kv_int("win", 5)
		win_min_bins = _cli_kv_int("winmin", -1)
		win_max_bins = _cli_kv_int("winmax", -1)
		step_bins = _cli_kv_int("step", 1)
		len_step_bins = _cli_kv_int("lenstep", 1)
		n_shuffles = _cli_kv_int("shuf", 50)
		n_splits = _cli_kv_int("splits", 5)
		reg = _cli_kv_float("reg", 1e-6)
		seed = _cli_kv_int("seed", 0)

		# Variable-window search only.
		# Defaults: if winmin/winmax not provided, use win as shorthand for winmin=winmax.
		if int(win_min_bins) <= 0 and int(win_max_bins) <= 0:
			win_min_bins = int(max(1, int(win_bins)))
			win_max_bins = int(win_min_bins)
		elif int(win_min_bins) <= 0:
			win_min_bins = int(max(1, int(win_bins)))
		elif int(win_max_bins) <= 0:
			win_max_bins = int(max(int(win_min_bins), int(win_bins)))

		(
			win_t0,
			win_t1,
			win_tc,
			win_len,
			A_win,
			A_shuf_win,
			deltaA_win,
		) = decode_press_window_search_variable(
			ds.lat_mu,
			y=y,
			dims=dims,
			t_sec=ds.t_sec,
			min_window_bins=int(win_min_bins),
			max_window_bins=int(win_max_bins),
			n_splits=int(n_splits),
			n_shuffles=int(n_shuffles),
			reg=float(reg),
			random_seed=int(seed),
			start_step_bins=int(step_bins),
			len_step_bins=int(max(1, len_step_bins)),
		)

		best_w = int(np.nanargmax(deltaA_win)) if int(deltaA_win.size) else 0
		chosen_t0 = float(win_t0[best_w])
		chosen_t1 = float(win_t1[best_w])
		chosen_len = int(win_len[best_w]) if int(win_len.size) else int(win_bins)
		win_desc = (
			f"winmin={int(win_min_bins)} winmax={int(win_max_bins)} "
			f"step={int(step_bins)} lenstep={int(max(1, len_step_bins))} | "
		)
		msg = (
			"Decode target: press vs no-press | "
			+ f"dims={dims.tolist()} | "
			+ win_desc
			+ f"best_window=[{chosen_t0:.3f},{chosen_t1:.3f}]s (bins={chosen_len}) (deltaA={float(deltaA_win[best_w]):.4f})"
		)
		print(msg)

		# Fit a final plane on the chosen window using all trials (visualization + fixed-plane scoring).
		# Use equal priors for a more intuitive midplane cut.
		# Map chosen_t0/t1 back to indices by nearest matches in ds.t_sec.
		tt = np.asarray(ds.t_sec, dtype=float).ravel()
		if int(tt.size) != int(ds.lat_mu.shape[1]):
			tt = np.arange(int(ds.lat_mu.shape[1]), dtype=float)
		# Recompute best window in index space to avoid floating point matching issues.
		T = int(ds.lat_mu.shape[1])
		# Re-enumerate windows in the same order as decode_press_window_search_variable.
		minL = int(max(1, int(win_min_bins)))
		maxL = int(max(minL, int(win_max_bins)))
		maxL = int(min(maxL, T))
		windows = []
		for L in range(int(minL), int(maxL) + 1, int(max(1, len_step_bins))):
			for t0 in range(0, int(T) - int(L) + 1, int(max(1, step_bins))):
				windows.append((int(t0), int(t0 + L)))
		best_t0, best_t1 = windows[int(best_w)] if windows else (0, int(T))
		win_bins_eff = int(best_t1 - best_t0)
		Xw_best = np.mean(np.asarray(ds.lat_mu[:, best_t0:best_t1, dims], dtype=float), axis=1)
		w, b = _fit_lda_binary(Xw_best, y, reg=float(reg), prior="equal")

		A_fixed, A_shuf_fixed, deltaA_fixed = score_fixed_plane_over_time(
			ds.lat_mu,
			y=y,
			dims=dims,
			w=w,
			b=b,
			n_shuffles=int(max(50, n_shuffles)),
			random_seed=int(seed),
		)

		# Export combined plot (window search + fixed-plane accuracy over time).
		stem = npz_path.stem
		out_plot = npz_path.parent / f"{stem}_decode_press_windowed_fixedplane.png"
		plot_window_search_and_fixed_plane(
			t_sec=ds.t_sec,
			win_t0=win_t0,
			win_t1=win_t1,
			win_tc=win_tc,
			deltaA_win=deltaA_win,
			A_fixed=A_fixed,
			A_shuf_fixed=A_shuf_fixed,
			deltaA_fixed=deltaA_fixed,
			chosen_t0=float(tt[best_t0]),
			chosen_t1=float(tt[best_t1 - 1]) if best_t1 - 1 < int(tt.size) else float(tt[-1]),
			title=(
				f"Press decode | dims={dims.tolist()} | winmin={int(win_min_bins)} winmax={int(win_max_bins)} "
				f"step={int(step_bins)} lenstep={int(max(1, len_step_bins))}"
			),
			out_path=out_plot,
			show=False,
		)

		# 3D plane widget uses window-mean points (one point per trial).
		best_time_center = float(tt[int(best_t0 + (win_bins_eff - 1) // 2)])
		show_decoder_plane_3d(
			X=Xw_best,
			y=y,
			w=w,
			b=b,
			dims=dims,
			title=(
				f"Decoder plane (window-mean) centered at t={best_time_center:.3f}s | winlen={win_bins_eff} | dims={dims.tolist()}"
				+ f" | winmin={int(win_min_bins)} winmax={int(win_max_bins)}"
				+ f" step={int(step_bins)} lenstep={int(max(1, len_step_bins))}"
			),
		)
		return

	if MODE in ("inspect", "view_model"):
		show_latent_cloud_widget(ds)
		return
	if MODE == "decode":
		raise ValueError("MODE='decode' requires CLI flag 'press'")
	raise NotImplementedError(f"Unknown MODE={MODE!r}")


if __name__ == "__main__":
	main()

