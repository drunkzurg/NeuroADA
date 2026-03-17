"""Inspect exported bGPFA latents (pre-decoder).

This script loads a single `*_bgpfa_latents.npz` export from `bgpfaRangeTrial.py`
and provides an interactive 3D widget for exploring the latent cloud.

It intentionally contains NO decoding / classifier logic.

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
					c = beh_per.astype(float)
					cmap = "tab10"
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

	cli_npz: str | None = None
	if len(sys.argv) >= 2 and str(sys.argv[1]).strip():
		cli_npz = str(sys.argv[1]).strip()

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
	if MODE in ("inspect", "view_model"):
		show_latent_cloud_widget(ds)
		return
	if MODE == "decode":
		raise NotImplementedError("MODE='decode' is not implemented yet (this file is currently pre-decoder only).")
	raise NotImplementedError(f"Unknown MODE={MODE!r}")


if __name__ == "__main__":
	main()

