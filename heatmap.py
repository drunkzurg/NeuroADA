# run: python heatmap.py path\to\file.csv
# saves: path\to\file_extinction_heatmap.png

import sys  # read command-line arg
from pathlib import Path  # paths for input/output
import numpy as np  # arrays
import pandas as pd  # read csv and groupby
import matplotlib.pyplot as plt  # plotting
from scipy.spatial.distance import pdist  # pairwise distances on rows
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list  # clustering + olo
from scipy.ndimage import gaussian_filter1d, uniform_filter1d  # time smoothing

# smoothing settings (no args)
# 0 = none, 1 = gaussian, 2 = sliding-window average
SMOOTH = 1
BIN_MS = 50          # each bin is 50 ms
GAUSS_SIGMA_MS = 80 # gaussian sigma (typical: 50–100 ms)
SW_WIDTH_MS = 200    # sliding window width (e.g., 200 ms)
SW_STEP_MS = 50      # step size (50 ms bins -> effectively step=1 bin)

# trial selection: each 1–150 block per rat is a distinct cell (ignore unit_id)


def load_df(csv_path: Path) -> pd.DataFrame:
	# schema: no headers -> 5 meta columns + 100 bins
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	cols = [
		"rat_id",
		"unit_id",
		"trial_num",
		"trial_type",
		"behavior",
	] + bin_cols
	return pd.read_csv(csv_path, header=None, names=cols)


def smooth_gaussian(data: np.ndarray, sigma_bins: float) -> np.ndarray:
	# smooth along time (axis=1) with gaussian kernel
	return gaussian_filter1d(data, sigma=sigma_bins, axis=1, mode="nearest")


def smooth_sliding(data: np.ndarray, win_bins: int) -> np.ndarray:
	# sliding-window average along time (axis=1); step is 1 bin -> same length
	win_bins = max(1, int(win_bins))
	return uniform_filter1d(data, size=win_bins, axis=1, mode="nearest")


def compute_extinction_plus_minus(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list[str]]:
	# assign a cell_id per rat: every time trial_num == 1, start a new cell block (1–150)
	df_in = df.sort_index().copy()
	df_in["cell_id"] = 0
	for rat, grp in df_in.groupby("rat_id"):
		idx = grp.index
		starts = (grp["trial_num"] == 1).astype(int)
		cell_id = starts.cumsum()
		df_in.loc[idx, "cell_id"] = cell_id

	# extinction window 50–150
	ext = df_in[(df_in["trial_num"] >= 50) & (df_in["trial_num"] <= 150)]

	# average bins per (rat_id, cell_id) separately for ds+ and ds-
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	plus_grp = ext[ext["trial_type"] == 1].groupby(["rat_id", "cell_id"]) [bin_cols].mean()
	minus_grp = ext[ext["trial_type"] == 0].groupby(["rat_id", "cell_id"]) [bin_cols].mean()

	# align both matrices on the union of (rat_id, cell_id)
	union_idx = sorted(set(plus_grp.index) | set(minus_grp.index))
	plus_aligned = plus_grp.reindex(union_idx).fillna(0.0)
	minus_aligned = minus_grp.reindex(union_idx).fillna(0.0)

	labels = [f"{r}_{c}" for r, c in union_idx]
	return plus_aligned.to_numpy(), minus_aligned.to_numpy(), labels


def sort_by_mean(data: np.ndarray) -> np.ndarray:
	# # sort rows by mean activity in 0..4 s (descending)
	# bin_sec = BIN_MS / 1000.0
	# start_idx = int((3.0 - (-1.0)) / bin_sec)  # 0 s -> index 20
	# end_idx = int((4 - (-1.0)) / bin_sec)    # 4 s -> index 90
	# end_idx = min(end_idx, data.shape[1] - 1)
	# window = data[:, start_idx : end_idx + 1]
	# return np.argsort(-window.mean(axis=1))
	return np.argsort(-data.mean(axis=1))


def sort_by_olo(data: np.ndarray) -> np.ndarray:
	# hierarchical clustering with optimal leaf ordering (correlation distance)
	n = data.shape[0]
	if n <= 1:
		return np.arange(n)
	D = pdist(data, metric="correlation")
	Z = linkage(D, method="average")
	Z_opt = optimal_leaf_ordering(Z, D)
	return leaves_list(Z_opt)


def sort_by_molo_avg(data: np.ndarray) -> np.ndarray:
	# modular leaf ordering by average merge distance (correlation distance)
	n = data.shape[0]
	if n <= 1:
		return np.arange(n)
	D = pdist(data, metric="correlation")
	Z = linkage(D, method="average")

	# children lookup: for node k>=n, children are Z[k-n, 0], Z[k-n, 1]
	def children(k: int):
		a, b = Z[k - n, 0], Z[k - n, 1]
		return int(a), int(b)

	# average distance for subtree and leaf order via recursion
	def visit(node: int):
		if node < n:
			return 0.0, [node], []
		left, right = children(node)
		avg_l, leaves_l, dists_l = visit(left)
		avg_r, leaves_r, dists_r = visit(right)
		d_self = float(Z[node - n, 2])
		dists = dists_l + dists_r + [d_self]
		avg_sub = float(np.mean(dists))
		if avg_l <= avg_r:
			leaves = leaves_l + leaves_r
		else:
			leaves = leaves_r + leaves_l
		return avg_sub, leaves, dists

	root = 2 * n - 2
	_, order, _ = visit(root)
	return np.array(order, dtype=int)


def sort_by_diagonal_sa(data: np.ndarray, start_order: np.ndarray | None = None) -> np.ndarray:
	# simulated annealing to maximize diagonal cohesiveness using gaussian weights over positions
	n = data.shape[0]
	if n <= 1:
		return np.arange(n)
	# correlation similarity between rows
	S = np.corrcoef(data)
	S = np.nan_to_num(S, nan=0.0)

	# gaussian diagonal weight matrix W[i,j] with sigma proportional to n
	i = np.arange(n)
	j = i[:, None]
	sigma = max(1.0, n / 6.0)
	W = np.exp(-((i - j) ** 2) / (2.0 * sigma * sigma))

	def score(order: np.ndarray) -> float:
		M = S[order][:, order]
		return float(np.sum(W * M))

	# initialize order
	if start_order is None:
		order = np.arange(n)
	else:
		order = np.array(start_order, dtype=int)

	best_order = order.copy()
	current_score = score(order)
	best_score = current_score

	# annealing hyperparameters scaled to n
	max_iter = int(min(4000, 30 * n))
	T = 1.0
	cooling = 0.995

	rng = np.random.default_rng()
	for _ in range(max_iter):
		a, b = rng.integers(0, n, size=2)
		if a == b:
			continue
		new_order = order.copy()
		new_order[a], new_order[b] = new_order[b], new_order[a]
		new_score = score(new_order)
		delta = new_score - current_score
		if delta > 0 or rng.random() < np.exp(delta / T):
			order = new_order
			current_score = new_score
			if current_score > best_score:
				best_score = current_score
				best_order = order.copy()
		T *= cooling

	return best_order


def sort_by_peak_time(data: np.ndarray) -> np.ndarray:
	# sort rows by time bin of maximum response (ascending)
	peaks = np.argmax(data, axis=1)
	return np.argsort(peaks)


def plot_pair_heatmap(data_plus: np.ndarray, data_minus: np.ndarray, labels: list[str], out_path: Path, title_prefix: str):
	n_units = data_plus.shape[0]
	time_axis = np.linspace(-1, 4, 100)

	fig, axes = plt.subplots(2, 1, figsize=(6, 8), constrained_layout=True)

	im1 = axes[0].imshow(
		data_plus,
		aspect="auto",
		interpolation="nearest",
		cmap="jet",
		vmin=-3,
		vmax=3,
		extent=[time_axis[0], time_axis[-1], 1, n_units],
		origin="lower",
	)
	axes[0].set_title(f"{title_prefix} ds+")
	axes[0].set_ylabel("cells")
	axes[0].axvline(0, color="white", linewidth=0.6)
	axes[0].axvline(3, color="white", linewidth=0.6) 
	axes[0].axvline(3.5, color="white", linewidth=0.6)
	fig.colorbar(im1, ax=axes[0])

	im2 = axes[1].imshow(
		data_minus,
		aspect="auto",
		interpolation="nearest",
		cmap="jet",
		vmin=-3,
		vmax=3,
		extent=[time_axis[0], time_axis[-1], 1, n_units],
		origin="lower",
	)
	axes[1].set_title(f"{title_prefix} ds-")
	axes[1].set_xlabel("time (s) from cue onset")
	axes[1].set_ylabel("cells")
	axes[1].axvline(0, color="white", linewidth=0.6)
	axes[1].axvline(3, color="white", linewidth=0.6)
	axes[1].axvline(3.5, color="white", linewidth=0.6)
	fig.colorbar(im2, ax=axes[1])

	# tiny y-axis labels
	for ax in axes:
		ax.set_yticks(np.arange(1, n_units + 1))
		ax.set_yticklabels(labels, fontsize=4)

	fig.savefig(out_path, dpi=200)
	print("total units:", n_units)
	print("saved:", out_path)


def main():
	csv_path = Path(sys.argv[1])
	df = load_df(csv_path)
	data_plus, data_minus, labels = compute_extinction_plus_minus(df)

	# optional smoothing across time
	if SMOOTH == 1:
		sigma_bins = GAUSS_SIGMA_MS / BIN_MS
		data_plus = smooth_gaussian(data_plus, sigma_bins)
		data_minus = smooth_gaussian(data_minus, sigma_bins)
	elif SMOOTH == 2:
		win_bins = SW_WIDTH_MS / BIN_MS  # step is 1 bin -> same length
		data_plus = smooth_sliding(data_plus, win_bins)
		data_minus = smooth_sliding(data_minus, win_bins)
	stem = csv_path.with_suffix("").stem
	out_dir = csv_path.parent

	# mean-based sort
	order_mean = sort_by_mean(data_plus)
	plus_mean = data_plus[order_mean, :]
	minus_mean = data_minus[order_mean, :]
	labels_mean = [labels[i] for i in order_mean]
	out_mean = out_dir / f"{stem}_extinction_heatmap_mean.png"
	plot_pair_heatmap(plus_mean, minus_mean, labels_mean, out_mean, title_prefix=f"{csv_path.name} mean-sorted")

	# olo-based sort
	order_olo = sort_by_olo(data_plus)
	plus_olo = data_plus[order_olo, :]
	minus_olo = data_minus[order_olo, :]
	labels_olo = [labels[i] for i in order_olo]
	out_olo = out_dir / f"{stem}_extinction_heatmap_olo.png"
	plot_pair_heatmap(plus_olo, minus_olo, labels_olo, out_olo, title_prefix=f"{csv_path.name} olo-sorted")

	# molo_avg-based sort
	order_mavg = sort_by_molo_avg(data_plus)
	plus_mavg = data_plus[order_mavg, :]
	minus_mavg = data_minus[order_mavg, :]
	labels_mavg = [labels[i] for i in order_mavg]
	out_mavg = out_dir / f"{stem}_extinction_heatmap_moloavg.png"
	plot_pair_heatmap(plus_mavg, minus_mavg, labels_mavg, out_mavg, title_prefix=f"{csv_path.name} molo-avg-sorted")

	# diagonal cohesiveness via simulated annealing (initialize from olo)
	order_diag = sort_by_diagonal_sa(data_plus, start_order=order_olo)
	plus_diag = data_plus[order_diag, :]
	minus_diag = data_minus[order_diag, :]
	labels_diag = [labels[i] for i in order_diag]
	out_diag = out_dir / f"{stem}_extinction_heatmap_diagsa.png"
	plot_pair_heatmap(plus_diag, minus_diag, labels_diag, out_diag, title_prefix=f"{csv_path.name} diagonal-sa")

	# peak-time sort
	order_peak = sort_by_peak_time(data_plus)
	plus_peak = data_plus[order_peak, :]
	minus_peak = data_minus[order_peak, :]
	labels_peak = [labels[i] for i in order_peak]
	out_peak = out_dir / f"{stem}_extinction_heatmap_peak.png"
	plot_pair_heatmap(plus_peak, minus_peak, labels_peak, out_peak, title_prefix=f"{csv_path.name} peak-sorted")


if __name__ == "__main__":
	main()

