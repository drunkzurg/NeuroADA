# python .\cueResponsiveness.py "csv_out\PFC_con_6.csv" "csv_out\PFC_str_6.csv" ->selection activated only
import sys  # read arg
from pathlib import Path  # paths
import numpy as np  # arrays
import pandas as pd  # csv
import matplotlib.pyplot as plt  # plot

# bins: 100 covering -1s..4s at 50 ms per bin
BIN_MS = 50
WIN_MS = 200  # window width
STEP_MS = 50  # slide step


def load_df(csv_path: Path) -> pd.DataFrame:
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	cols = [
		"rat_id",
		"unit_id",
		"trial_num",
		"trial_type",
		"behavior",
	] + bin_cols
	return pd.read_csv(csv_path, header=None, names=cols)


def build_cells_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
	# assign cell_id per rat: new cell starts when trial_num==1
	df = df.sort_index().copy()
	df["cell_id"] = 0
	for rat, grp in df.groupby("rat_id"):
		idx = grp.index
		starts = (grp["trial_num"] == 1).astype(int)
		df.loc[idx, "cell_id"] = starts.cumsum()

	# extinction trials: 50..150
	ext = df[(df["trial_num"] >= 50) & (df["trial_num"] <= 150)]

	bin_cols = [f"bin_{i+1}" for i in range(100)]
	plus = ext[ext["trial_type"] == 1].groupby(["rat_id", "cell_id"]) [bin_cols].mean()
	minus = ext[ext["trial_type"] == 0].groupby(["rat_id", "cell_id"]) [bin_cols].mean()

	idx_union = sorted(set(plus.index) | set(minus.index))
	plus = plus.reindex(idx_union).fillna(0.0)
	minus = minus.reindex(idx_union).fillna(0.0)
	labels = [f"{r}_{c}" for r, c in idx_union]
	return plus.to_numpy(), minus.to_numpy(), labels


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


def zscore_by_baseline(X: np.ndarray, t: np.ndarray, baseline_range: tuple[float, float]) -> np.ndarray:
	mask = (t >= baseline_range[0]) & (t < baseline_range[1])
	mu = X[:, mask].mean(axis=1, keepdims=True)
	sd = X[:, mask].std(axis=1, ddof=0, keepdims=True)
	sd[sd == 0] = 1.0
	return (X - mu) / sd


def window_means(Z: np.ndarray, wins: list[tuple[int, int]]) -> np.ndarray:
	return np.stack([Z[:, s:e].mean(axis=1) for (s, e) in wins], axis=1)


def percent_curves(Xp: np.ndarray, Xm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	# baseline -1..0s for ToneR/S windows
	t = time_axis()
	wins, centers = window_indices(domain_end=3.5)
	Zp = zscore_by_baseline(Xp, t, (-1.0, 0.0))
	Zm = zscore_by_baseline(Xm, t, (-1.0, 0.0))
	Wp = window_means(Zp, wins)
	Wm = window_means(Zm, wins)
	act_p = (Wp > 2.0).mean(axis=0) * 100.0
	inh_p = (Wp < -2.0).mean(axis=0) * 100.0
	act_m = (Wm > 2.0).mean(axis=0) * 100.0
	inh_m = (Wm < -2.0).mean(axis=0) * 100.0
	return centers, act_p, act_m, inh_p, inh_m


def epoch_percentages_dsplus(Xp: np.ndarray) -> dict:
	# compute per-epoch activated/inhibited percentages for DS+
	t = time_axis()
	wins, centers = window_indices(domain_end=3.5)
	# masks for epoch windows based on centers
	er_mask = (centers >= 0.0) & (centers <= 0.4)  # ToneR
	es_mask = (centers >= 0.5) & (centers <= 3.0)  # ToneS
	el_mask = (centers >= 3.0) & (centers <= 3.4)  # Lever

	# baselines
	Z_rs = zscore_by_baseline(Xp, t, (-1.0, 0.0))
	W_rs = window_means(Z_rs, wins)
	Z_l = zscore_by_baseline(Xp, t, (2.0, 3.0))
	W_l = window_means(Z_l, wins)

	# activation/inhibition criteria per epoch
	act_r = (W_rs[:, er_mask] > 2.0).sum(axis=1) >= 1
	act_s = (W_rs[:, es_mask] > 2.0).sum(axis=1) >= 6
	act_l = (W_l[:, el_mask] > 2.0).sum(axis=1) >= 1
	inh_r = (W_rs[:, er_mask] < -2.0).sum(axis=1) >= 1
	inh_s = (W_rs[:, es_mask] < -2.0).sum(axis=1) >= 6
	inh_l = (W_l[:, el_mask] < -2.0).sum(axis=1) >= 1

	# counts and percentages
	total = Xp.shape[0]
	def stats(act: np.ndarray, inh: np.ndarray) -> dict:
		act_n = int(act.sum())
		inh_n = int(inh.sum())
		return {
			"act": (act.mean() * 100.0),
			"inh": (inh.mean() * 100.0),
			"act_n": act_n,
			"inh_n": inh_n,
			"total": total,
		}

	return {
		"ToneR": stats(act_r, inh_r),
		"ToneS": stats(act_s, inh_s),
		"Lever": stats(act_l, inh_l),
	}


def plot_combined_dsplus(csv_path_a: Path, csv_path_b: Path):
	# load both datasets
	df_a = load_df(csv_path_a)
	df_b = load_df(csv_path_b)
	Xp_a, _, labels_a = build_cells_matrix(df_a)
	Xp_b, _, labels_b = build_cells_matrix(df_b)
	per_a = epoch_percentages_dsplus(Xp_a)
	per_b = epoch_percentages_dsplus(Xp_b)

	print("files:", csv_path_a, "|", csv_path_b)
	print("rats (A/B):", int(df_a["rat_id"].nunique()), "/", int(df_b["rat_id"].nunique()))
	print("cells (A/B):", len(labels_a), "/", len(labels_b))

	# concise responsive counts per epoch (activated, inhibited)
	def fmt_counts(per: dict, epoch: str) -> str:
		p = per[epoch]
		return f"{p['act_n']},{p['inh_n']}"

	for e in ["ToneR", "ToneS", "Lever"]:
		print(f"{e} responsive (control,stressed): {fmt_counts(per_a, e)} | {fmt_counts(per_b, e)}")

	# build grouped bar chart
	epochs = ["ToneR", "ToneS", "Lever"]
	act_a = [per_a[e]["act"] for e in epochs]
	inh_a = [per_a[e]["inh"] for e in epochs]
	act_b = [per_b[e]["act"] for e in epochs]
	inh_b = [per_b[e]["inh"] for e in epochs]

	x = np.arange(len(epochs))
	width = 0.35
	outline_shrink = 0.02  # reduce outline bar width so stroke sits flush

	fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)

	# activated bars (filled) - base of stack
	bars_a = ax.bar(x - width/2, act_a, width, label="control activated", color="#0077ff")
	bars_b = ax.bar(x + width/2, act_b, width, label="stressed activated", color="#ff2f00")

	# inhibited bars (outline-only) stacked on top of activated
	ax.bar(x - width/2, inh_a, width - outline_shrink, label="control inhibited", facecolor="none", edgecolor="#0077ff", linewidth=1.5, linestyle="--", bottom=act_a)
	ax.bar(x + width/2, inh_b, width - outline_shrink, label="stressed inhibited", facecolor="none", edgecolor="#ff2f00", linewidth=1.5, linestyle="--", bottom=act_b)

	ax.set_xticks(x)
	ax.set_xticklabels(["Tone_R", "Tone_S", "Lever"]) 
	ax.set_ylabel("cells % responsive")
	ax.set_ylim(0, 25)
	ax.legend()

	# hide top and right spines
	ax.spines['top'].set_visible(False)
	ax.spines['right'].set_visible(False)

	out_png = csv_path_a.parent / f"{csv_path_a.stem}_and_{csv_path_b.stem}_dsplus_epoch_bars.png"
	fig.savefig(out_png, dpi=200)
	print("saved:", out_png)


def plot_epoch_timecourses_dsplus(csv_path_a: Path, csv_path_b: Path):
	# load datasets and build DS+ matrices
	df_a = load_df(csv_path_a)
	df_b = load_df(csv_path_b)
	Xp_a, _, labels_a = build_cells_matrix(df_a)
	Xp_b, _, labels_b = build_cells_matrix(df_b)

	# compute Z over windows (baseline −1..0 s)
	t = time_axis()
	wins, centers = window_indices(domain_end=3.5)
	Z_a = zscore_by_baseline(Xp_a, t, (-1.0, 0.0))
	Z_b = zscore_by_baseline(Xp_b, t, (-1.0, 0.0))
	W_a = window_means(Z_a, wins)  # shape: neurons x time
	W_b = window_means(Z_b, wins)

	# epoch masks
	mR = (centers >= 0.0) & (centers <= 0.4)
	mS = (centers >= 0.5) & (centers <= 3.0)
	mL = (centers >= 3.0) & (centers <= 3.4)

	# # selection rules (|Z|>2)
	# def select_indices(W: np.ndarray, mask: np.ndarray, min_bins: int) -> np.ndarray:
	# 	return (np.abs(W[:, mask]) > 2.0).sum(axis=1) >= min_bins

	# selection rules (activated only: Z>2)
	def select_indices(W: np.ndarray, mask: np.ndarray, min_bins: int) -> np.ndarray:
		return (W[:, mask] > 2.0).sum(axis=1) >= min_bins

	# selection rules (inhibited only: Z<-2)
	# def select_indices(W: np.ndarray, mask: np.ndarray, min_bins: int) -> np.ndarray:
	# 	return (W[:, mask] <- 2.0).sum(axis=1) >= min_bins

	idx_R_a = select_indices(W_a, mR, 1)
	idx_S_a = select_indices(W_a, mS, 6)
	idx_L_a = select_indices(W_a, mL, 1)
	idx_R_b = select_indices(W_b, mR, 1)
	idx_S_b = select_indices(W_b, mS, 6)
	idx_L_b = select_indices(W_b, mL, 1)

	# helper to mean±SEM for indices
	def mean_sem(W: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
		if idx.sum() == 0:
			return np.zeros(W.shape[1]), np.zeros(W.shape[1])
		M = W[idx].mean(axis=0)
		S = W[idx].std(axis=0) / np.sqrt(idx.sum())
		return M, S

	M_R_a, S_R_a = mean_sem(W_a, idx_R_a)
	M_S_a, S_S_a = mean_sem(W_a, idx_S_a)
	M_L_a, S_L_a = mean_sem(W_a, idx_L_a)
	M_R_b, S_R_b = mean_sem(W_b, idx_R_b)
	M_S_b, S_S_b = mean_sem(W_b, idx_S_b)
	M_L_b, S_L_b = mean_sem(W_b, idx_L_b)

	# spread stats (band width = 2*SEM), reported within epoch windows
	def spread_stats(centers: np.ndarray, sem: np.ndarray, mask: np.ndarray) -> tuple[float, float, float, float, float]:
		width = 2.0 * sem[mask]
		avg = float(width.mean()) if width.size else 0.0
		if width.size:
			imax = int(np.argmax(width))
			imin = int(np.argmin(width))
			max_v = float(width[imax])
			min_v = float(width[imin])
			max_t = float(centers[mask][imax])
			min_t = float(centers[mask][imin])
		else:
			max_v = min_v = max_t = min_t = 0.0
		return avg, max_v, max_t, min_v, min_t

	def print_spread(name: str, mask: np.ndarray, Sa: np.ndarray, Sb: np.ndarray):
		avg_a, max_a, tmax_a, min_a, tmin_a = spread_stats(centers, Sa, mask)
		avg_b, max_b, tmax_b, min_b, tmin_b = spread_stats(centers, Sb, mask)
		print(f"{name} spread (2*SEM z; control/stressed): avg {avg_a:.2f}/{avg_b:.2f}, max {max_a:.2f}@{tmax_a:.2f}s/{max_b:.2f}@{tmax_b:.2f}s, min {min_a:.2f}@{tmin_a:.2f}s/{min_b:.2f}@{tmin_b:.2f}s")

	print_spread("ToneR", mR, S_R_a, S_R_b)
	print_spread("ToneS", mS, S_S_a, S_S_b)
	print_spread("Lever", mL, S_L_a, S_L_b)

	# plot three stacked subplots: ToneR, ToneS, Lever (DS+ only)
	fig, axes = plt.subplots(3, 1, figsize=(8, 10), constrained_layout=True, sharex=True)

	def plot_band(ax, x, mean, sem, color, label):
		ax.plot(x, mean, color=color, lw=1.5, label=label)
		ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.25)

	# ToneR
	ax = axes[0]
	plot_band(ax, centers, M_R_a, S_R_a, "#0077ff", "control")
	plot_band(ax, centers, M_R_b, S_R_b, "#ff2f00", "stressed")
	ax.set_ylabel("z-score")
	ax.set_title("Tone_R FR")

	# ToneS
	ax = axes[1]
	plot_band(ax, centers, M_S_a, S_S_a, "#0077ff", "control")
	plot_band(ax, centers, M_S_b, S_S_b, "#ff2f00", "stressed")
	ax.set_ylabel("z-score")
	ax.set_title("Tone_S FR")

	# Lever
	ax = axes[2]
	plot_band(ax, centers, M_L_a, S_L_a, "#0077ff", "control")
	plot_band(ax, centers, M_L_b, S_L_b, "#ff2f00", "stressed")
	ax.set_ylabel("z-score")
	ax.set_title("Lever FR")

	for ax in axes:
		ax.set_xlim(-1.0, 3.5)
		ax.legend()
		# hide top and right spines (lines)
		ax.spines['top'].set_visible(False)
		ax.spines['right'].set_visible(False)
		# ensure x-axis tick labels are visible on all subplots
		ax.tick_params(axis='x', which='both', labelbottom=True)

	out_png = csv_path_a.parent \
		/ f"{csv_path_a.stem}_and_{csv_path_b.stem}_dsplus_epoch_timecourses.png"
	fig.savefig(out_png, dpi=200)
	print("saved:", out_png)


def main():
	args = [Path(p) for p in sys.argv[1:]]
	if len(args) == 2:
		plot_combined_dsplus(args[0], args[1])
		plot_epoch_timecourses_dsplus(args[0], args[1])
	else:
		print("usage: python cueResponsiveness.py <control_csv> <stressed_csv>")


if __name__ == "__main__":
	main()
