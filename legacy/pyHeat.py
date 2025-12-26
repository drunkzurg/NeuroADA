import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Simple settings you can change
# Which CSV to plot (relative to project root)
CSV_FILE = "Neuronal Data/PFC_str_6.csv"  # e.g., "Neuronal Data/PFC_str_6.csv"
# Put strongest responders at bottom (True uses descending sort)
STRONGEST_BOTTOM = True
# Image origin: "upper" (MATLAB-like top row first) or "lower"
ORIGIN = "lower"

def load_csv(csv_path: Path) -> pd.DataFrame:
	df = pd.read_csv(csv_path)
	# Ensure expected columns exist
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	missing = [c for c in [
		"rat_id", "unit_id", "trial_num", "trial_type", "behavior"
	] + bin_cols if c not in df.columns]
	if missing:
		raise ValueError(f"Missing columns in CSV: {missing}")
	return df

def compute_unit_means(df: pd.DataFrame):
	bin_cols = [f"bin_{i+1}" for i in range(100)]
	# Split DS+ and DS-
	plus = df[df["trial_type"] == 1]
	minus = df[df["trial_type"] == 0]

	# Use all units present in the dataset (not just DS+)
	units = np.sort(df["unit_id"].unique())

	# Average across trials, then reindex to include units missing in a condition
	plus_means = plus.groupby("unit_id")[bin_cols].mean().reindex(units)
	minus_means = minus.groupby("unit_id")[bin_cols].mean().reindex(units)

	DSplus_mean = plus_means.to_numpy()
	DSminus_mean = minus_means.to_numpy()
	return DSplus_mean, DSminus_mean, units


def sort_by_window(DSplus_mean: np.ndarray, window_bins=(21, 90)):
	# MATLAB used 21:90 (1-indexed). Python slices are 0-indexed and end-exclusive.
	start = window_bins[0] - 1
	end = window_bins[1]  # inclusive in MATLAB -> end-exclusive here is fine
	window_avg = DSplus_mean[:, start:end].mean(axis=1)
	sort_idx = np.argsort(-window_avg) if STRONGEST_BOTTOM else np.argsort(window_avg)
	return sort_idx


def plot_heatmaps(DSplus_sorted: np.ndarray, DSminus_sorted: np.ndarray, out_path: Path, title_prefix: str):
	nUnits = DSplus_sorted.shape[0]
	time_axis = np.linspace(-1, 4, 100)

	fig, axes = plt.subplots(2, 1, figsize=(6, 5), constrained_layout=True)

	im1 = axes[0].imshow(
		DSplus_sorted,
		aspect="auto",
		interpolation="nearest",
		cmap="jet",
		vmin=-3,
		vmax=3,
		extent=[time_axis[0], time_axis[-1], 1, nUnits],
		origin=ORIGIN,
	)
	axes[0].set_title(f"{title_prefix}  DS+")
	axes[0].set_ylabel("Neurons (sorted)")
	axes[0].axvline(0, color="k")
	axes[0].axvline(3, color="k")
	fig.colorbar(im1, ax=axes[0])

	im2 = axes[1].imshow(
		DSminus_sorted,
		aspect="auto",
		interpolation="nearest",
		cmap="jet",
		vmin=-3,
		vmax=3,
		extent=[time_axis[0], time_axis[-1], 1, nUnits],
		origin=ORIGIN,
	)
	axes[1].set_title(f"{title_prefix}  DS-")
	axes[1].set_xlabel("Time (s) from cue onset")
	axes[1].set_ylabel("Neurons (sorted)")
	axes[1].axvline(0, color="k")
	axes[1].axvline(3, color="k")

	fig.suptitle("dmPFC extinction ses")
	out_path.parent.mkdir(parents=True, exist_ok=True)
	fig.savefig(out_path, dpi=200)
	print("Saved figure:", out_path)


def main():
	root = Path(__file__).parent
	csv_path = root / CSV_FILE
	df = load_csv(csv_path)

	DSplus_mean, DSminus_mean, units = compute_unit_means(df)

	sort_idx = sort_by_window(DSplus_mean, window_bins=(21, 90))
	DSplus_sorted = DSplus_mean[sort_idx, :]
	DSminus_sorted = DSminus_mean[sort_idx, :]

	out_png = csv_path.with_suffix("")
	out_png = out_png.parent / f"{out_png.stem}_heatmap.png"
	plot_heatmaps(DSplus_sorted, DSminus_sorted, out_png, title_prefix=csv_path.name)


if __name__ == "__main__":
	main()
