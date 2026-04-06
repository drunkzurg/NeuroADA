
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


@dataclass(frozen=True)
class LatentsDataset:
	lat_mu: np.ndarray  # (n_trials, T, d_lat)
	order: np.ndarray  # (d_lat,)
	t_sec: np.ndarray  # (T,)
	trial_nums: np.ndarray  # (n_trials,)
	press_mask: np.ndarray  # (n_trials,)
	trial_type: np.ndarray | None
	rat_id: int | None
	model_info: dict[str, Any]


def _safe_int(x: object, default: int) -> int:
	try:
		return int(x)
	except Exception:
		return int(default)


def load_latents_npz(npz_path: str | Path) -> LatentsDataset:
	npz_path = Path(npz_path)
	if not npz_path.exists():
		raise FileNotFoundError(str(npz_path))
	data = np.load(npz_path, allow_pickle=True)
	lat_mu = np.asarray(data["lat_mu"], dtype=float)
	order = np.asarray(data["order"], dtype=int)
	t_sec = np.asarray(data["t_sec"], dtype=float)
	trial_nums = np.asarray(data["trial_nums"], dtype=int)
	press_mask = np.asarray(data["press_mask"], dtype=bool)
	trial_type = np.asarray(data["trial_type"], dtype=int) if "trial_type" in data.files else None
	rat_id = _safe_int(data["rat_id"], -1) if "rat_id" in data.files else None

	model_info: dict[str, Any] = {}
	model_info_obj = data.get("model_info", None)
	if model_info_obj is not None:
		try:
			model_info = dict(model_info_obj.item())
		except Exception:
			model_info = {}
	else:
		for k in data.files:
			if k.startswith("model_"):
				model_info[k[6:]] = data[k].tolist() if hasattr(data[k], "tolist") else data[k]

	if lat_mu.ndim != 3:
		raise ValueError("lat_mu must be (n_trials, T, d_lat)")
	n_trials, T, _d_lat = (int(lat_mu.shape[0]), int(lat_mu.shape[1]), int(lat_mu.shape[2]))
	if int(t_sec.size) != int(T):
		t_sec = np.arange(T, dtype=float)
	if int(trial_nums.size) != int(n_trials):
		trial_nums = np.arange(n_trials, dtype=int)
	if int(press_mask.size) != int(n_trials):
		raise ValueError("press_mask must match n_trials")

	return LatentsDataset(
		lat_mu=lat_mu,
		order=order,
		t_sec=t_sec,
		trial_nums=trial_nums,
		press_mask=press_mask,
		trial_type=trial_type,
		rat_id=rat_id,
		model_info=model_info,
	)


def _parse_dims_manual(text: str, *, d_lat: int) -> np.ndarray:
	parts = [p.strip() for p in str(text).split(",") if p.strip()]
	idx: list[int] = []
	for p in parts[:3]:
		try:
			idx.append(int(p))
		except Exception:
			pass
	if len(idx) != 3:
		idx = [0, 1, 2]
	idx = [max(0, min(int(d_lat - 1), int(k))) for k in idx]
	return np.asarray(idx, dtype=int)


def _choose_dims(ds: LatentsDataset, *, mode: Literal["ard", "manual"], manual: str) -> np.ndarray:
	d_lat = int(ds.lat_mu.shape[2])
	if mode == "manual":
		return _parse_dims_manual(manual, d_lat=d_lat)
	ordr = np.asarray(ds.order, dtype=int).ravel()
	if int(ordr.size) >= 3:
		idx = np.asarray(ordr[:3], dtype=int)
	else:
		idx = np.asarray([0, 1, 2], dtype=int)
	idx = np.clip(idx, 0, max(0, d_lat - 1)).astype(int)
	return idx


def _weighted_centroid(X: np.ndarray, w: np.ndarray) -> np.ndarray:
	# X: (T,3), w: (T,)
	w = np.asarray(w, dtype=float).ravel()
	if int(w.size) != int(X.shape[0]):
		raise ValueError("weights size mismatch")
	ws = float(np.sum(w))
	if ws <= 0:
		return np.mean(X, axis=0)
	return (w[:, None] * X).sum(axis=0) / ws


def _orthogonal_procrustes_rotation(A: np.ndarray, B: np.ndarray, w: np.ndarray) -> np.ndarray:
	"""Find R (3x3) minimizing sum_t w_t ||A_t R - B_t||^2.

	A and B should already be centered consistently.
	"""
	A = np.asarray(A, dtype=float)
	B = np.asarray(B, dtype=float)
	w = np.asarray(w, dtype=float).ravel()
	if A.shape != B.shape or A.ndim != 2 or int(A.shape[1]) != 3:
		raise ValueError("A and B must be (T,3) with same shape")
	if int(w.size) != int(A.shape[0]):
		raise ValueError("w must be (T,)")
	# Cross-covariance
	C = A.T @ (w[:, None] * B)
	U, _S, Vt = np.linalg.svd(C, full_matrices=True)
	R = U @ Vt
	# Enforce proper rotation (no reflection)
	if float(np.linalg.det(R)) < 0.0:
		Vt2 = Vt.copy()
		Vt2[-1, :] *= -1.0
		R = U @ Vt2
	return np.asarray(R, dtype=float)


@dataclass(frozen=True)
class AlignmentResult:
	aligned: np.ndarray  # (n,T,3)
	template: np.ndarray  # (T,3)
	R: np.ndarray  # (n,3,3)
	trans: np.ndarray  # (n,3)
	err_rms: np.ndarray  # (n,)
	w_time: np.ndarray  # (T,)


def _generalized_procrustes_trajectories(
	X: np.ndarray,
	*,
	w_time: np.ndarray,
	align_w_time: np.ndarray,
	max_iter: int = 20,
	tol: float = 1e-6,
) -> AlignmentResult:
	"""Weighted generalized Procrustes over a set of trajectories.

	- Translation: match weighted centroid over align_w_time.
	- Rotation: weighted orthogonal Procrustes using w_time.
	"""
	X = np.asarray(X, dtype=float)
	if X.ndim != 3 or int(X.shape[2]) != 3:
		raise ValueError("X must be (n,T,3)")
	n, T, _ = (int(X.shape[0]), int(X.shape[1]), int(X.shape[2]))
	w_time = np.asarray(w_time, dtype=float).ravel()
	align_w_time = np.asarray(align_w_time, dtype=float).ravel()
	if int(w_time.size) != int(T) or int(align_w_time.size) != int(T):
		raise ValueError("weight vectors must be (T,)")
	if n < 1:
		raise ValueError("Need at least 1 trajectory")

	# Initial centroids (per trial) and group centroid.
	centroids = np.stack([_weighted_centroid(X[i], align_w_time) for i in range(n)], axis=0)
	mu0 = np.mean(centroids, axis=0)
	Y = X - centroids[:, None, :] + mu0[None, None, :]
	template = np.mean(Y, axis=0)

	R_all = np.tile(np.eye(3, dtype=float)[None, :, :], (n, 1, 1))
	trans_all = np.zeros((n, 3), dtype=float)

	prev = template.copy()
	for _it in range(int(max_iter)):
		mu_t = _weighted_centroid(template, align_w_time)
		aligned_list = []
		for i in range(n):
			mu_i = _weighted_centroid(X[i], align_w_time)
			A = X[i] - mu_i[None, :]
			B = template - mu_t[None, :]
			R = _orthogonal_procrustes_rotation(A, B, w_time)
			Yi = (X[i] - mu_i[None, :]) @ R + mu_t[None, :]
			aligned_list.append(Yi)
			R_all[i] = R
			trans_all[i] = (mu_t - (mu_i @ R))
		aligned = np.stack(aligned_list, axis=0)
		template = np.mean(aligned, axis=0)
		delta = float(np.linalg.norm(template - prev) / max(1e-12, np.linalg.norm(prev)))
		prev = template.copy()
		if delta < float(tol):
			break

	# Final aligned and RMS errors over alignment-emphasis window.
	mu_t = _weighted_centroid(template, align_w_time)
	aligned_list2 = []
	err = np.zeros((n,), dtype=float)
	for i in range(n):
		mu_i = _weighted_centroid(X[i], align_w_time)
		R = R_all[i]
		Yi = (X[i] - mu_i[None, :]) @ R + mu_t[None, :]
		aligned_list2.append(Yi)
		diff = (Yi - template)
		err[i] = float(np.sqrt(np.sum(align_w_time * np.sum(diff * diff, axis=1)) / max(1e-12, np.sum(align_w_time))))
	aligned = np.stack(aligned_list2, axis=0)

	return AlignmentResult(
		aligned=aligned,
		template=np.asarray(template, dtype=float),
		R=np.asarray(R_all, dtype=float),
		trans=np.asarray(trans_all, dtype=float),
		err_rms=np.asarray(err, dtype=float),
		w_time=np.asarray(w_time, dtype=float),
	)



def _make_time_weights(
	t_sec: np.ndarray,
	*,
	align_tmax: float,
	early_weight: float,
	late_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
	"""Return (w_time, align_w_time).

	- w_time: weights used for rotation objective (early emphasized).
	- align_w_time: weights used for translation anchoring + error RMS.
	"""
	tt = np.asarray(t_sec, dtype=float).ravel()
	T = int(tt.size)
	if T < 1:
		return np.ones((0,), dtype=float), np.ones((0,), dtype=float)
	early_mask = (tt <= float(align_tmax))
	w = np.full((T,), float(max(1e-6, late_weight)), dtype=float)
	w[early_mask] = float(max(1e-6, early_weight))
	# Translation/error uses only the emphasized region (hard focus)
	aw = np.zeros((T,), dtype=float)
	aw[early_mask] = float(max(1e-6, early_weight))
	if float(np.sum(aw)) <= 0.0:
		aw = w.copy()
	return w, aw


@dataclass(frozen=True)
class GroupAligned:
	name: str
	mask: np.ndarray  # (n_trials,)
	res: AlignmentResult | None
	color: str


def _align_groups(
	*,
	lat3: np.ndarray,
	t_sec: np.ndarray,
	press_mask: np.ndarray,
	align_tmax: float,
	early_weight: float,
	late_weight: float,
	max_iter: int,
	tol: float,
) -> tuple[GroupAligned, GroupAligned, GroupAligned]:
	press_mask = np.asarray(press_mask, dtype=bool).ravel()
	n_trials = int(lat3.shape[0])
	if int(press_mask.size) != int(n_trials):
		raise ValueError("press_mask mismatch")
	w_time, align_w_time = _make_time_weights(
		t_sec,
		align_tmax=float(align_tmax),
		early_weight=float(early_weight),
		late_weight=float(late_weight),
	)

	# Align ALL trials into a single shared coordinate frame, then compute group
	# templates/clouds as subsets of that aligned space.
	res_all = _generalized_procrustes_trajectories(
		np.asarray(lat3, dtype=float),
		w_time=w_time,
		align_w_time=align_w_time,
		max_iter=int(max_iter),
		tol=float(tol),
	)

	def _subset(mask: np.ndarray) -> AlignmentResult | None:
		mask = np.asarray(mask, dtype=bool)
		idx = np.flatnonzero(mask)
		if int(idx.size) < 1:
			return None
		aligned = np.asarray(res_all.aligned[idx, :, :], dtype=float)
		template = np.mean(aligned, axis=0)
		# RMS errors relative to the group template (still in the shared space)
		diff = aligned - template[None, :, :]
		den = float(max(1e-12, np.sum(align_w_time)))
		err = np.sqrt(np.sum(align_w_time[None, :] * np.sum(diff * diff, axis=2), axis=1) / den)
		return AlignmentResult(
			aligned=aligned,
			template=np.asarray(template, dtype=float),
			R=np.asarray(res_all.R[idx, :, :], dtype=float),
			trans=np.asarray(res_all.trans[idx, :], dtype=float),
			err_rms=np.asarray(err, dtype=float),
			w_time=np.asarray(w_time, dtype=float),
		)

	all_mask = np.ones((n_trials,), dtype=bool)
	press = (press_mask == True)
	nopress = ~press

	g_all = GroupAligned(name="all", mask=all_mask, res=res_all, color="#1a202c")
	g_p = GroupAligned(name="press", mask=press, res=_subset(press), color="#2b6cb0")
	g_n = GroupAligned(name="no-press", mask=nopress, res=_subset(nopress), color="#d53f8c")
	return g_all, g_p, g_n


def show_widget(
	*,
	ds: LatentsDataset,
	initial_dims_mode: Literal["ard", "manual"] = "ard",
	initial_dims_manual: str = "0,1,2",
	initial_align_tmax: float = 0.5,
) -> None:
	import contextlib
	import os
	import sys

	import matplotlib
	import matplotlib.pyplot as plt
	from matplotlib.widgets import CheckButtons, RadioButtons, Slider, TextBox

	# Keep matplotlib quiet; some backends print navigation/help text to stdout.
	try:
		matplotlib.set_loglevel("warning")
	except Exception:
		pass

	lat = np.asarray(ds.lat_mu, dtype=float)
	tt = np.asarray(ds.t_sec, dtype=float).ravel()
	_n_trials, T, d_lat = (int(lat.shape[0]), int(lat.shape[1]), int(lat.shape[2]))

	# Figure layout: single 3D axis + right control panel.
	fig = plt.figure(figsize=(12.4, 7.2))
	panel_rect = [0.78, 0.08, 0.21, 0.86]
	ax_main = fig.add_axes([0.05, 0.08, 0.72, 0.86], projection="3d")

	ax_panel = fig.add_axes(panel_rect)
	ax_panel.set_xticks([])
	ax_panel.set_yticks([])
	for sp in ax_panel.spines.values():
		sp.set_visible(True)
	ax_panel.patch.set_alpha(0.0)
	ctrl_left = panel_rect[0] + 0.02

	# Widgets
	ax_group = fig.add_axes([ctrl_left, 0.82, 0.17, 0.12])
	group_sel = RadioButtons(ax_group, labels=["group: all", "group: press", "group: no-press"], active=0)

	ax_checks = fig.add_axes([ctrl_left, 0.72, 0.17, 0.10])
	checks = CheckButtons(
		ax_checks,
		labels=["show points", "show mean"],
		actives=[True, True],
	)

	ax_dims_mode = fig.add_axes([ctrl_left, 0.62, 0.17, 0.08])
	dims_mode = RadioButtons(ax_dims_mode, labels=["dims: ARD top3", "dims: manual"], active=(0 if initial_dims_mode == "ard" else 1))
	ax_dims_box = fig.add_axes([ctrl_left, 0.58, 0.17, 0.04])
	dims_box = TextBox(ax_dims_box, "manual dims", initial=str(initial_dims_manual))

	ax_tmin = fig.add_axes([ctrl_left, 0.52, 0.17, 0.03])
	s_tmin = Slider(ax_tmin, "tmin", float(tt.min()), float(tt.max()), valinit=float(tt.min()))
	ax_tmax = fig.add_axes([ctrl_left, 0.48, 0.17, 0.03])
	s_tmax = Slider(ax_tmax, "tmax", float(tt.min()), float(tt.max()), valinit=float(tt.max()))

	ax_align = fig.add_axes([ctrl_left, 0.42, 0.17, 0.03])
	s_align_tmax = Slider(ax_align, "align tmax", float(tt.min()), float(tt.max()), valinit=float(initial_align_tmax))

	ax_ew = fig.add_axes([ctrl_left, 0.38, 0.17, 0.03])
	s_ew = Slider(ax_ew, "early wt", 1.0, 50.0, valinit=10.0)
	ax_lw = fig.add_axes([ctrl_left, 0.34, 0.17, 0.03])
	s_lw = Slider(ax_lw, "late wt", 0.0, 10.0, valinit=1.0)

	ax_stride = fig.add_axes([ctrl_left, 0.28, 0.17, 0.03])
	s_stride = Slider(ax_stride, "stride", 1.0, 30.0, valinit=5.0, valstep=1.0)

	ax_alpha_pts = fig.add_axes([ctrl_left, 0.24, 0.17, 0.03])
	s_alpha_pts = Slider(ax_alpha_pts, "pts alpha", 0.01, 1.0, valinit=0.10)

	info_ax = fig.add_axes([ctrl_left, 0.08, 0.17, 0.14])
	info_ax.set_axis_off()
	info_text = info_ax.text(0.0, 1.0, "", va="top", ha="left", fontsize=9)

	# State + cache
	state = {
		"dims": _choose_dims(ds, mode=("ard" if initial_dims_mode == "ard" else "manual"), manual=str(initial_dims_manual)),
		"aligned": None,
		"align_params": None,
	}

	artists: list[object] = []

	def _clear_main():
		# Remove only the artists we added; keep 3D view/limits intact.
		nonlocal artists
		for a in artists:
			try:
				a.remove()
			except Exception:
				pass
		artists = []

	def _axes_style(title: str):
		ax_main.set_title(title)
		ax_main.set_xticks([])
		ax_main.set_yticks([])
		ax_main.set_zticks([])

	def _get_dims_from_ui() -> np.ndarray:
		lab = str(dims_mode.value_selected)
		if "manual" in lab:
			return _parse_dims_manual(dims_box.text, d_lat=d_lat)
		return _choose_dims(ds, mode="ard", manual=dims_box.text)

	def _maybe_realign(force: bool = False):
		dims = _get_dims_from_ui()
		align_tmax = float(s_align_tmax.val)
		ew = float(s_ew.val)
		lw = float(s_lw.val)
		params = (tuple(int(x) for x in dims.tolist()), float(align_tmax), float(ew), float(lw))
		if (not force) and state["align_params"] == params and state["aligned"] is not None:
			return
		lat3 = np.asarray(lat[:, :, dims], dtype=float)
		g_all, g_p, g_n = _align_groups(
			lat3=lat3,
			t_sec=tt,
			press_mask=np.asarray(ds.press_mask, dtype=bool),
			align_tmax=float(align_tmax),
			early_weight=float(ew),
			late_weight=float(lw),
			max_iter=20,
			tol=1e-6,
		)
		state["dims"] = dims
		state["aligned"] = (g_all, g_p, g_n)
		state["align_params"] = params

		# Update info
		def _summ(g: GroupAligned) -> str:
			if g.res is None:
				return f"{g.name}: n=0"
			n = int(g.res.aligned.shape[0])
			m = float(np.mean(g.res.err_rms)) if n > 0 else float("nan")
			return f"{g.name}: n={n} rms={m:.3g}"
		info_text.set_text("\n".join([_summ(g_all), _summ(g_p), _summ(g_n)]))

	def _plot_group(g: GroupAligned):
		_clear_main()
		if g.res is None:
			_axes_style(f"{g.name} (n=0)")
			return
		res = g.res
		aligned = np.asarray(res.aligned, dtype=float)
		template = np.asarray(res.template, dtype=float)

		show_points, show_mean = checks.get_status()

		# Time mask for display
		tmin = float(min(s_tmin.val, s_tmax.val))
		tmax = float(max(s_tmin.val, s_tmax.val))
		mask_t = (tt >= tmin) & (tt <= tmax)
		idx_t = np.flatnonzero(mask_t)
		if int(idx_t.size) < 2:
			idx_t = np.arange(T, dtype=int)

		stride = int(max(1, int(s_stride.val)))
		idx_t = idx_t[::stride]
		alpha_pts = float(s_alpha_pts.val)

		if bool(show_points):
			pts = aligned[:, idx_t, :].reshape(-1, 3)
			sc = ax_main.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=6, alpha=alpha_pts, c=g.color, linewidths=0)
			artists.append(sc)
		if bool(show_mean):
			mu = template[idx_t, :]
			ln, = ax_main.plot(mu[:, 0], mu[:, 1], mu[:, 2], color=g.color, linewidth=2.0)
			artists.append(ln)

		_axes_style(f"{g.name}")

	def _redraw(_evt=None):
		_maybe_realign(force=False)
		g_all, g_p, g_n = state["aligned"]
		lab = str(group_sel.value_selected)
		if "press" in lab and "no-press" not in lab:
			_plot_group(g_p)
		elif "no-press" in lab:
			_plot_group(g_n)
		else:
			_plot_group(g_all)
		fig.canvas.draw_idle()

	def _on_alignment_change(_evt=None):
		_maybe_realign(force=True)
		_redraw()

	# Wire events
	checks.on_clicked(_redraw)
	group_sel.on_clicked(_redraw)
	dims_mode.on_clicked(_on_alignment_change)
	dims_box.on_submit(lambda _t: _on_alignment_change())
	s_align_tmax.on_changed(_on_alignment_change)
	s_ew.on_changed(_on_alignment_change)
	s_lw.on_changed(_on_alignment_change)
	for s in (s_tmin, s_tmax, s_stride, s_alpha_pts):
		s.on_changed(_redraw)

	# Initial
	_maybe_realign(force=True)
	_redraw()
	fig.suptitle("procrustes-l3: trajectory alignment")
	# Avoid writing navigation/keymap chatter to the active terminal.
	with open(os.devnull, "w") as _devnull:
		with contextlib.redirect_stdout(_devnull):
			plt.show()
	try:
		sys.stdout.flush()
	except Exception:
		pass


def main(argv: list[str] | None = None) -> None:
	parser = argparse.ArgumentParser(description="Procrustes-L3: align latent trajectories (all/press/no-press)")
	parser.add_argument("npz", help="Path to *_latents.npz export")
	parser.add_argument("--dims-mode", choices=["ard", "manual"], default="ard")
	parser.add_argument("--dims", default="0,1,2", help="Manual dims if --dims-mode manual")
	parser.add_argument("--align-tmax", type=float, default=0.5, help="End time (s) for baseline emphasis (-1..align-tmax)")
	args = parser.parse_args(argv)

	ds = load_latents_npz(args.npz)
	show_widget(
		ds=ds,
		initial_dims_mode=str(args.dims_mode),
		initial_dims_manual=str(args.dims),
		initial_align_tmax=float(args.align_tmax),
	)


if __name__ == "__main__":
	main()

