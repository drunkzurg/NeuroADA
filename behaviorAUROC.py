# run: python behaviorAUROC.py path\to\file.csv
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# bins: 100 covering -1s..4s at 50 ms per bin
BIN_MS = 50
WIN_MS = 200  # window width


def load_df(csv_path: Path) -> pd.DataFrame:
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	cols = [
		"rat_id",
		"unit_id",
		"trial_num",
		"trial_type",  # 1=DS+, 0=DS−
		"behavior",
	] + bin_cols
	return pd.read_csv(csv_path, header=None, names=cols)


def assign_cell_ids(df: pd.DataFrame) -> pd.DataFrame:
	df = df.sort_index().copy()
	df["cell_id"] = 0
	for rat, grp in df.groupby("rat_id"):
		idx = grp.index
		starts = (grp["trial_num"] == 1).astype(int)
		df.loc[idx, "cell_id"] = starts.cumsum()
	return df


def time_axis() -> np.ndarray:
	return np.arange(100) * (BIN_MS / 1000.0) - 1.0


def window_indices(domain_end=3.5) -> tuple[list[tuple[int, int]], np.ndarray]:
	t = time_axis()
	win_bins = int(WIN_MS / BIN_MS)
	end_idx = np.max(np.where(t <= domain_end)[0])
	starts = list(range(0, end_idx - win_bins + 2))  # inclusive last start
	wins = [(s, s + win_bins) for s in starts]
	centers = np.array([t[s:s + win_bins].mean() for s in starts])
	return wins, centers


def trial_window_means(row_bins: np.ndarray, wins: list[tuple[int, int]]) -> np.ndarray:
	return np.array([row_bins[s:e].mean() for (s, e) in wins], dtype=float)


def prepare_trials(df: pd.DataFrame) -> tuple[dict, list[tuple[int, int]], np.ndarray]:
	# restrict to extinction trials (50..150) and DS+ only
	df = df[(df["trial_num"] >= 50) & (df["trial_num"] <= 150)].copy()
	wins, centers = window_indices(domain_end=3.5)
	bin_cols = [f"bin_{i+1}" for i in range(100)]

	per_cell: dict[tuple[int, int], dict[str, np.ndarray]] = {}
	for (rat, cell), grp in df.groupby(["rat_id", "cell_id"]):
		ds = grp[grp["trial_type"] == 1]
		if len(ds) == 0:
			per_cell[(rat, cell)] = {"Xp": None, "Xm": None}
			continue
		# behavior split: press (>0) vs no-press (<=0)
		press_rows = ds[ds["behavior"] > 0]
		nopress_rows = ds[ds["behavior"] <= 0]
		X_press = np.stack([trial_window_means(r, wins) for r in press_rows[bin_cols].to_numpy()], axis=0) if len(press_rows) > 0 else None
		X_nopress = np.stack([trial_window_means(r, wins) for r in nopress_rows[bin_cols].to_numpy()], axis=0) if len(nopress_rows) > 0 else None
		# store as Xp/Xm to reuse downstream auROC code
		per_cell[(rat, cell)] = {"Xp": X_press, "Xm": X_nopress}
	return per_cell, wins, centers


def auroc_from_samples(x_pos: np.ndarray, x_neg: np.ndarray) -> float:
	n_pos = len(x_pos)
	n_neg = len(x_neg)
	if n_pos == 0 or n_neg == 0:
		return 0.5
	vals = np.concatenate([x_pos, x_neg])
	labels = np.concatenate([np.ones(n_pos, dtype=int), np.zeros(n_neg, dtype=int)])
	# average ranks for ties
	sort_idx = np.argsort(vals, kind="mergesort")
	sorted_vals = vals[sort_idx]
	ranks = np.zeros_like(vals, dtype=float)
	i = 0
	while i < len(vals):
		j = i
		while j + 1 < len(vals) and sorted_vals[j + 1] == sorted_vals[i]:
			j += 1
		r = (i + 1 + j + 1) / 2.0  # average rank
		ranks[sort_idx[i:j + 1]] = r
		i = j + 1
	# sum ranks for positives
	pos_ranks = ranks[labels == 1].sum()
	U = pos_ranks - n_pos * (n_pos + 1) / 2.0
	auc = U / (n_pos * n_neg)
	return float(auc)


def auroc_curves(per_cell: dict, wins: list[tuple[int, int]]) -> dict:
	L = len(wins)
	curves: dict[tuple[int, int], np.ndarray] = {}
	for key, d in per_cell.items():
		Xp, Xm = d["Xp"], d["Xm"]
		if Xp is None or Xm is None or Xp.shape[0] == 0 or Xm.shape[0] == 0:
			continue
		auc_t = np.zeros(L, dtype=float)
		for k in range(L):
			auc_t[k] = auroc_from_samples(Xp[:, k], Xm[:, k])
		curves[key] = auc_t
	return curves


def epoch_masks(centers: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	mB = (centers >= -1.0) & (centers < 0.0)   # baseline
	mR = (centers >= 0.0) & (centers <= 0.4)   # ToneR
	mS = (centers >= 0.5) & (centers <= 3.0)   # ToneS
	mL = (centers >= 3.0) & (centers <= 3.4)   # Lever
	return mB, mR, mS, mL


def selectivity_Z(auc_t: np.ndarray, mB: np.ndarray, mR: np.ndarray, mS: np.ndarray, mL: np.ndarray) -> tuple[dict, dict]:
	base_mu = float(auc_t[mB].mean()) if mB.any() else 0.5
	base_sd = float(auc_t[mB].std(ddof=0)) if mB.any() else 0.0
	if base_sd == 0.0:
		base_sd = 1.0
	def z_for(mask: np.ndarray) -> tuple[float, float, float]:
		if not mask.any():
			return 0.0, 0.0, 0.0
		epoch_mu = float(auc_t[mask].mean())
		Z = (epoch_mu - base_mu) / base_sd
		delta = epoch_mu - base_mu
		return Z, epoch_mu, delta
	Z_R, mu_R, d_R = z_for(mR)
	Z_S, mu_S, d_S = z_for(mS)
	Z_L, mu_L, d_L = z_for(mL)
	Zs = {"ToneR": Z_R, "ToneS": Z_S, "Lever": Z_L}
	stats = {"ToneR": (base_mu, mu_R, d_R), "ToneS": (base_mu, mu_S, d_S), "Lever": (base_mu, mu_L, d_L)}
	return Zs, stats


def baseline_tendency(curves: dict, mB: np.ndarray):
	# Compute across-neuron baseline auROC summary: mean, sd, and fraction > 0.5
	if not mB.any() or not curves:
		return None
	vals = []
	for _, auc_t in curves.items():
		vals.append(float(auc_t[mB].mean()))
	if not vals:
		return None
	arr = np.array(vals, dtype=float)
	return float(arr.mean()), float(arr.std(ddof=0)), float((arr > 0.5).mean())


def plot_auroc_timecourse(csv_path: Path):
	df = load_df(csv_path)
	df = assign_cell_ids(df)
	# DS+ extinction trial counts (unique trials across neurons)
	ds_ext = df[(df["trial_num"] >= 50) & (df["trial_num"] <= 150) & (df["trial_type"] == 1)].copy()
	if not ds_ext.empty:
		trial_level = ds_ext.groupby(["rat_id", "trial_num"])['behavior'].max()
		press_n = int((trial_level > 0).sum())
		nopress_n = int((trial_level <= 0).sum())
	else:
		press_n = 0
		nopress_n = 0
	per_cell, wins, centers = prepare_trials(df)
	curves = auroc_curves(per_cell, wins)
	mB, mR, mS, mL = epoch_masks(centers)

	# determine selective neurons by Z>2 per epoch
	select_R = []
	select_S = []
	select_L = []
	for _, auc_t in curves.items():
		Zs, _ = selectivity_Z(auc_t, mB, mR, mS, mL)
#   abs?
		# select_R.append(abs(Zs["ToneR"]) > 2.0)
		# select_S.append(abs(Zs["ToneS"]) > 2.0)
		# select_L.append(abs(Zs["Lever"]) > 2.0)
# 	neg?
		# select_R.append(Zs["ToneR"] < -2.0)
		# select_S.append(Zs["ToneS"] < -2.0)
		# select_L.append(Zs["Lever"] < -2.0)
	# pos?
		select_R.append(Zs["ToneR"] > 2.0)
		select_S.append(Zs["ToneS"] > 2.0)
		select_L.append(Zs["Lever"] > 2.0)

	# aggregate trajectories
	def mean_curve(mask_keys: list[bool]) -> np.ndarray:
		keys = [k for k, m in zip(curves.keys(), mask_keys) if m]
		if len(keys) == 0:
			return np.full_like(centers, 0.5, dtype=float)
		arr = np.stack([curves[k] for k in keys], axis=0)
		return arr.mean(axis=0)

	M_R = mean_curve(select_R)
	M_S = mean_curve(select_S)
	M_L = mean_curve(select_L)

	# concise summary
	print("file:", csv_path)
	print(f"DS+ extinction trials: presses {press_n}, no-presses {nopress_n}")
	print("neurons considered:", len(curves))
	print("selective counts:",
	      f"ToneR {int(np.sum(select_R))}",
	      f"ToneS {int(np.sum(select_S))}",
	      f"Lever {int(np.sum(select_L))}")

	# baseline tendency across neurons (pre-cue auROC)
	bt = baseline_tendency(curves, mB)
	if bt is not None:
		mean_b, sd_b, frac_above = bt
		print(f"baseline tendency: mean {mean_b:.3f}, sd {sd_b:.3f}, frac(>0.5) {frac_above:.3f}")

	# plot auROC(t) population trajectories
	fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
	ax.plot(centers, M_R, linestyle=":", color="#333333", lw=2.0, label="ToneR")
	ax.plot(centers, M_S, linestyle="--", color="#333333", lw=2.0, label="ToneS")
	ax.plot(centers, M_L, linestyle="-", color="#333333", lw=2.0, label="Lever")
	ax.axhline(0.5, color="#999999", lw=1.0, linestyle="-")
	ax.set_xlim(-1.0, 3.5)
#  y axis scaling
	# ax.set_ylim(0.35, 0.70)
	ax.set_ylim(0, 1)
	ax.set_xlabel("time (s)")
	ax.set_ylabel("auROC")
	ax.legend()
	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)
	out_png = csv_path.parent / f"{csv_path.stem}_behavior_auroc_timecourse.png"
	fig.savefig(out_png, dpi=200)
	print("saved:", out_png)


def main():
	args = [Path(p) for p in sys.argv[1:]]
	if len(args) == 1:
		plot_auroc_timecourse(args[0])
	else:
		print("usage: python behaviorAUROC.py <csv_file>")


if __name__ == "__main__":
	main()
