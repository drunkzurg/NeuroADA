"""Decode behavioral/experimental features from exported bGPFA latents.

This script expects the bGPFA range-trial pipeline to have exported a .npz
artifact via `export_bgpfa_latents_npz(...)` in `bgpfaRangeTrial.py`.

The exported latents are assumed to be a per-(trial,time) latent mean tensor.
Decoders can be trained either:
  - per-trial (summarize over time), or
  - per-(trial,time) sample (flatten all timepoints).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np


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
		model_info=model_info,
	)


def _standardize_train_apply(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	mu = X_train.mean(axis=0, keepdims=True)
	sd = X_train.std(axis=0, keepdims=True)
	sd = np.where(sd > 1e-12, sd, 1.0)
	return (X_train - mu) / sd, (X_test - mu) / sd


def _sigmoid(z: np.ndarray) -> np.ndarray:
	# Numerically stable logistic.
	z = np.clip(z, -50.0, 50.0)
	return 1.0 / (1.0 + np.exp(-z))


def _fit_logreg_l2(
	X: np.ndarray,
	y: np.ndarray,
	l2: float = 1.0,
	n_steps: int = 3000,
	lr: float = 0.1,
) -> tuple[np.ndarray, float]:
	"""Very small, dependency-free L2 logistic regression.

	Returns (w, b) minimizing negative log-likelihood + 0.5*l2*||w||^2.
	"""
	X = np.asarray(X, dtype=float)
	y = np.asarray(y, dtype=float)
	if X.ndim != 2:
		raise ValueError("X must be 2D")
	if y.ndim != 1 or y.shape[0] != X.shape[0]:
		raise ValueError("y must be 1D and match X")

	n, p = X.shape
	w = np.zeros((p,), dtype=float)
	b = 0.0

	for _ in range(int(n_steps)):
		logits = X @ w + b
		p_hat = _sigmoid(logits)
		# gradients
		err = p_hat - y
		grad_w = (X.T @ err) / n + l2 * w
		grad_b = float(err.mean())
		w -= lr * grad_w
		b -= lr * grad_b

	return w, b


def _auc_roc(y_true01: np.ndarray, scores: np.ndarray) -> float:
	"""AUC via rank statistic; y_true01 is 0/1."""
	y = np.asarray(y_true01, dtype=int)
	s = np.asarray(scores, dtype=float)
	pos = y == 1
	neg = y == 0
	n_pos = int(pos.sum())
	n_neg = int(neg.sum())
	if n_pos == 0 or n_neg == 0:
		return float("nan")
	ranks = np.argsort(np.argsort(s)) + 1  # 1..n
	sum_pos_ranks = float(ranks[pos].sum())
	auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
	return float(auc)


def make_design_matrix(
	ds: LatentsDataset,
	mode: Literal["trial_mean", "flatten_time"] = "trial_mean",
	use_top_k: int | None = 3,
) -> tuple[np.ndarray, np.ndarray]:
	"""Return (X, y) for a press vs no-press decoder.

	- `trial_mean`: X has shape (n_trials, k)
	- `flatten_time`: X has shape (n_trials*n_time, k) and y repeats per timepoint
	"""
	lat = ds.lat_mu
	if lat.ndim != 3:
		raise ValueError("Expected lat_mu with shape (n_trials, n_time, d_lat)")
	if use_top_k is None:
		idx = np.arange(lat.shape[2])
	else:
		k = int(use_top_k)
		idx = np.asarray(ds.order[:k], dtype=int)
	lat_k = lat[:, :, idx]

	if mode == "trial_mean":
		X = lat_k.mean(axis=1)
		y = ds.press_mask.astype(int)
		return X, y
	if mode == "flatten_time":
		n_trials, n_time, k = lat_k.shape
		X = lat_k.reshape(n_trials * n_time, k)
		y = np.repeat(ds.press_mask.astype(int), n_time)
		return X, y

	raise ValueError(f"Unknown mode: {mode}")


def cv_decode_press(
	X: np.ndarray,
	y: np.ndarray,
	n_splits: int = 5,
	seed: int = 0,
	l2: float = 1.0,
) -> dict[str, float]:
	"""Stratified-ish CV by shuffling indices within class."""
	rng = np.random.default_rng(int(seed))
	y = np.asarray(y, dtype=int)
	idx0 = np.where(y == 0)[0]
	idx1 = np.where(y == 1)[0]
	rng.shuffle(idx0)
	rng.shuffle(idx1)
	folds0 = np.array_split(idx0, int(n_splits))
	folds1 = np.array_split(idx1, int(n_splits))
	auc_scores: list[float] = []
	acc_scores: list[float] = []

	for k in range(int(n_splits)):
		test_idx = np.concatenate([folds0[k], folds1[k]])
		train_idx = np.setdiff1d(np.arange(y.size), test_idx, assume_unique=False)

		X_train, X_test = X[train_idx], X[test_idx]
		y_train, y_test = y[train_idx], y[test_idx]
		X_train, X_test = _standardize_train_apply(X_train, X_test)
		w, b = _fit_logreg_l2(X_train, y_train, l2=float(l2))
		scores = X_test @ w + b
		p_hat = _sigmoid(scores)
		auc_scores.append(_auc_roc(y_test, scores))
		pred = (p_hat >= 0.5).astype(int)
		acc_scores.append(float((pred == y_test).mean()))

	return {
		"auc_mean": float(np.nanmean(auc_scores)),
		"auc_std": float(np.nanstd(auc_scores)),
		"acc_mean": float(np.mean(acc_scores)),
		"acc_std": float(np.std(acc_scores)),
		"n": int(y.size),
	}


def cv_decode_binary(
	X: np.ndarray,
	y01: np.ndarray,
	*,
	name: str,
	n_splits: int = 5,
	seed: int = 0,
	l2: float = 1.0,
) -> dict[str, float]:
	y01 = np.asarray(y01, dtype=int)
	uniq = np.unique(y01)
	if uniq.size != 2 or not np.all(np.isin(uniq, [0, 1])):
		return {
			"auc_mean": float("nan"),
			"auc_std": float("nan"),
			"acc_mean": float("nan"),
			"acc_std": float("nan"),
			"n": int(y01.size),
		}
	return cv_decode_press(X, y01, n_splits=int(n_splits), seed=int(seed), l2=float(l2))


def main() -> None:
	# If NPZ_PATH is left as None, we auto-pick the most recent export.
	NPZ_PATH: str | None = None
	MODE: Literal["trial_mean", "flatten_time"] = "trial_mean"
	TOP_K = 3

	if NPZ_PATH is None:
		base = Path("csv_out") / "bgpfa_range_trial"
		candidates = sorted(base.glob("*_bgpfa_latents.npz"), key=lambda p: p.stat().st_mtime)
		if not candidates:
			raise FileNotFoundError(
				"No '*_bgpfa_latents.npz' found under csv_out/bgpfa_range_trial/. "
				"Run bgpfaRangeTrial.py with EXPORT_BGPFA_LATENTS=True to generate one."
			)
		npz_path = candidates[-1]
	else:
		npz_path = Path(NPZ_PATH)

	ds = load_latents_npz(npz_path)
	validate_dataset(ds)
	X, y = make_design_matrix(ds, mode=MODE, use_top_k=TOP_K)
	metrics_press = cv_decode_binary(X, y, name="press", n_splits=5, seed=0, l2=1.0)

	print(f"Loaded: {npz_path.name}")
	print("NPZ tags:", ", ".join(sorted([k for k in [
		"rat_id" if ds.rat_id is not None else None,
		"condition" if ds.condition is not None else None,
		"trial_nums",
		"press_mask",
		"behavior" if ds.behavior is not None else None,
		"trial_type" if ds.trial_type is not None else None,
		"rat_id_trials" if ds.rat_id_trials is not None else None,
		"cell_ids" if ds.cell_ids is not None else None,
	] if k is not None])))
	meta_bits = []
	if ds.rat_id is not None:
		meta_bits.append(f"rat={ds.rat_id}")
	if ds.condition is not None:
		meta_bits.append(f"condition={ds.condition}")
	if ds.cell_ids is not None:
		meta_bits.append(f"cells={int(ds.cell_ids.size)}")
	print(f"lat_mu shape: {ds.lat_mu.shape}  | using top-k={TOP_K}  | mode={MODE}" + (" | " + " ".join(meta_bits) if meta_bits else ""))
	if ds.model_info:
		print(f"model_info keys: {sorted(ds.model_info.keys())}")
	print(
		f"Press decoder: AUC={metrics_press['auc_mean']:.3f}±{metrics_press['auc_std']:.3f}  "
		f"ACC={metrics_press['acc_mean']:.3f}±{metrics_press['acc_std']:.3f}  n={metrics_press['n']}"
	)

	# Optional second feature: DS trial type (1=DS+, 0=DS-), only meaningful if both present.
	if ds.trial_type is not None and MODE == "trial_mean":
		y_ds = (ds.trial_type > 0).astype(int)
		metrics_ds = cv_decode_binary(X, y_ds, name="ds_plus", n_splits=5, seed=0, l2=1.0)
		print(
			f"DS+ decoder:   AUC={metrics_ds['auc_mean']:.3f}±{metrics_ds['auc_std']:.3f}  "
			f"ACC={metrics_ds['acc_mean']:.3f}±{metrics_ds['acc_std']:.3f}  n={metrics_ds['n']}"
		)


if __name__ == "__main__":
	main()

