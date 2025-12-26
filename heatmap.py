# run: python heatmap.py path\to\file.csv
# saves: path\to\file_extinction_heatmap.png

import sys  # read command-line arg
from pathlib import Path  # paths for input/output
import numpy as np  # arrays
import pandas as pd  # read csv and groupby
import matplotlib.pyplot as plt  # plotting
from scipy.spatial.distance import pdist  # pairwise distances on rows
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list  # clustering + olo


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


def compute_extinction_means(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
	# select extinction trials 50–150
	ext = df[(df["trial_num"] >= 50) & (df["trial_num"] <= 150)]

	# average bins per unique (rat_id, unit_id)
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	grp = ext.groupby(["rat_id", "unit_id"]) [bin_cols].mean()

	# sort rows by average activity across all time bins (descending)
	row_mean = grp.mean(axis=1)
	grp = grp.loc[row_mean.sort_values(ascending=False).index]

	# labels for y-axis as ratid_unitid (combined across rats)
	labels = [f"{r}_{u}" for r, u in grp.index]

	return grp.to_numpy(), labels


def sort_by_mean(data: np.ndarray) -> np.ndarray:
	# sort rows by mean activity (descending)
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


def plot_heatmap(data: np.ndarray, labels: list[str], out_path: Path, title_prefix: str):
	n_units = data.shape[0]
	time_axis = np.linspace(-1, 4, 100)

	fig, ax = plt.subplots(1, 1, figsize=(6, 4), constrained_layout=True)

	im = ax.imshow(
		data,
		aspect="auto",
		interpolation="nearest",
		cmap="jet",
		vmin=-3,
		vmax=3,
		extent=[time_axis[0], time_axis[-1], 1, n_units],
		origin="lower",
	)
	ax.set_title(f"{title_prefix} extinction")
	ax.set_xlabel("time (s) from cue onset")
	ax.set_ylabel("neurons (sorted)")
	ax.axvline(0, color="k")
	ax.axvline(3, color="k")
	fig.colorbar(im, ax=ax)

	# y-axis tick labels (ratid_unitid). make extremely small
	ax.set_yticks(np.arange(1, n_units + 1))
	ax.set_yticklabels(labels, fontsize=4)

	fig.savefig(out_path, dpi=200)
	print("total units:", n_units)
	print("saved:", out_path)


def main():
	csv_path = Path(sys.argv[1])
	df = load_df(csv_path)
	data, labels = compute_extinction_means(df)
	stem = csv_path.with_suffix("").stem
	out_dir = csv_path.parent

	# mean-based sort
	order_mean = sort_by_mean(data)
	data_mean = data[order_mean, :]
	labels_mean = [labels[i] for i in order_mean]
	out_mean = out_dir / f"{stem}_extinction_heatmap_mean.png"
	plot_heatmap(data_mean, labels_mean, out_mean, title_prefix=f"{csv_path.name} mean-sorted")

	# olo-based sort
	order_olo = sort_by_olo(data)
	data_olo = data[order_olo, :]
	labels_olo = [labels[i] for i in order_olo]
	out_olo = out_dir / f"{stem}_extinction_heatmap_olo.png"
	plot_heatmap(data_olo, labels_olo, out_olo, title_prefix=f"{csv_path.name} olo-sorted")


if __name__ == "__main__":
	main()

