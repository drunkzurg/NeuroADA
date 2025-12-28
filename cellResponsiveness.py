# run: python cellResponsiveness.py path\to\file.csv
# saves: path\to\file_responsive.png
# for combined DS+: python cellResponsiveness.py path\to\str.csv path\to\con.csv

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


def plot_responsive(csv_path: Path):
	df = load_df(csv_path)
	Xp, Xm, labels = build_cells_matrix(df)
	centers, act_p, act_m, inh_p, inh_m = percent_curves(Xp, Xm)

	# metadata
	print("file:", csv_path)
	print("rats:", int(df["rat_id"].nunique()))
	print("cells:", len(labels))

	fig, axes = plt.subplots(2, 1, figsize=(5, 6), constrained_layout=True)

	# activated (cyan)
	axes[0].plot(centers, act_p, color="#0077ff", lw=1, label="ds+ activated")
	axes[0].plot(centers, act_m, color="#0077ff", lw=1, ls="--", label="ds- activated")
	axes[0].set_xlim(-1.0, 3.5)
	axes[0].set_ylim(0, 20)
	axes[0].set_ylabel("cells (%)")
	axes[0].axvline(0, color="k", lw=0.3)
	axes[0].axvline(3, color="k", lw=0.3)
	axes[0].axvline(3.5, color="k", lw=0.3)
	axes[0].legend()

	# inhibited (magenta)
	axes[1].plot(centers, inh_p, color="#ff2f00", lw=1, label="ds+ inhibited")
	axes[1].plot(centers, inh_m, color="#ff2f00", lw=1, ls="--", label="ds- inhibited")
	axes[1].set_xlim(-1.0, 3.5)
	axes[1].set_ylim(0, 20)
	axes[1].set_ylabel("cells (%)")
	axes[1].axvline(0, color="k", lw=0.3)
	axes[1].axvline(3, color="k", lw=0.3)
	axes[1].axvline(3.5, color="k", lw=0.3)
	axes[1].legend()
 
	# bottom-only numeric labels at -1, 0, 1, 2, 3 (axis hidden)
	for xval in (-1, 0, 1, 2, 3):
		axes[0].text(
			xval,
			-0.03,
			str(xval),
			transform=axes[0].get_xaxis_transform(),
			ha="center",
			va="top",
			color="black",
			fontsize=8,
			clip_on=False,
		)
		axes[1].text(
			xval,
			-0.03,
			str(xval),
			transform=axes[1].get_xaxis_transform(),
			ha="center",
			va="top",
			color="black",
			fontsize=8,
			clip_on=False,
		)


	# hide x-axis lines, ticks, and labels on both panels
	for ax in axes:
		ax.get_xaxis().set_visible(False)
		ax.spines['bottom'].set_visible(False)
		ax.spines['top'].set_visible(False)
		ax.spines['right'].set_visible(False)

	out_png = csv_path.with_suffix("")
	out_png = out_png.parent / f"{out_png.stem}_responsive.png"
	fig.savefig(out_png, dpi=200)
	print("saved:", out_png)


def plot_combined_dsplus(csv_path_a: Path, csv_path_b: Path):
	# load both datasets
	df_a = load_df(csv_path_a)
	df_b = load_df(csv_path_b)
	Xp_a, Xm_a, labels_a = build_cells_matrix(df_a)
	Xp_b, Xm_b, labels_b = build_cells_matrix(df_b)
	centers_a, act_p_a, _, inh_p_a, _ = percent_curves(Xp_a, Xm_a)
	centers_b, act_p_b, _, inh_p_b, _ = percent_curves(Xp_b, Xm_b)

	print("files:", csv_path_a, "|", csv_path_b)
	print("rats (A/B):", int(df_a["rat_id"].nunique()), "/", int(df_b["rat_id"].nunique()))
	print("cells (A/B):", len(labels_a), "/", len(labels_b))

	fig, axes = plt.subplots(2, 1, figsize=(5, 6), constrained_layout=True)

	# activated (ds+ from both)
	axes[0].set_title("DS+ Activated")
	# axes[0].plot(centers_a, act_p_a, color="#0077ff", lw=1, label=f"{csv_path_a.stem} ds+ activated")
	axes[0].plot(centers_a, act_p_a, color="#0077ff", lw=1, label=f"control")
	axes[0].plot(centers_b, act_p_b, color="#0077ff", lw=1, ls="--", label=f"stressed")
	axes[0].set_xlim(-1.0, 3.5)
	axes[0].set_ylim(0, 20)
	axes[0].set_ylabel("cells (%)")
	axes[0].axvline(0, color="k", lw=0.3)
	axes[0].axvline(3, color="k", lw=0.3)
	axes[0].axvline(3.5, color="k", lw=0.3)
	axes[0].legend()

	# inhibited (ds+ from both)
	axes[1].set_title("DS+ Inhibited")
	axes[1].plot(centers_a, inh_p_a, color="#ff2f00", lw=1, label=f"control")
	axes[1].plot(centers_b, inh_p_b, color="#ff2f00", lw=1, ls="--", label=f"stressed")
	axes[1].set_xlim(-1.0, 3.5)
	axes[1].set_ylim(0, 20)
	axes[1].set_ylabel("cells (%)")
	axes[1].axvline(0, color="k", lw=0.3)
	axes[1].axvline(3, color="k", lw=0.3)
	axes[1].axvline(3.5, color="k", lw=0.3)
	axes[1].legend()

	# bottom-only numeric labels at -1, 0, 1, 2, 3 (axis hidden)
	for xval in (-1, 0, 1, 2, 3):
		axes[0].text(
			xval,
			-0.03,
			str(xval),
			transform=axes[0].get_xaxis_transform(),
			ha="center",
			va="top",
			color="black",
			fontsize=8,
			clip_on=False,
		)
		axes[1].text(
			xval,
			-0.03,
			str(xval),
			transform=axes[1].get_xaxis_transform(),
			ha="center",
			va="top",
			color="black",
			fontsize=8,
			clip_on=False,
		)

	# hide x-axis lines, ticks, and labels on both panels
	for ax in axes:
		ax.get_xaxis().set_visible(False)
		ax.spines['bottom'].set_visible(False)
		ax.spines['top'].set_visible(False)
		ax.spines['right'].set_visible(False)

	out_png = csv_path_a.parent / f"{csv_path_a.stem}_and_{csv_path_b.stem}_dsplus_responsive.png"
	fig.savefig(out_png, dpi=200)
	print("saved:", out_png)


def main():
	args = [Path(p) for p in sys.argv[1:]]
	if len(args) == 1:
		plot_responsive(args[0])
	elif len(args) == 2:
		plot_combined_dsplus(args[0], args[1])
	else:
		print("usage: python cellResponsiveness.py <csv_path> [<csv_path_b>]")


if __name__ == "__main__":
	main()
