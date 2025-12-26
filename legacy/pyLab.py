from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


def load_main_matrix(mat_path: Path) -> np.ndarray:
	data = loadmat(mat_path.as_posix(), squeeze_me=True)
	keys = [k for k in data.keys() if not k.startswith("__")]

	# Try to pick the variable matching the file name; else first key
	stem = mat_path.stem
	key = stem if stem in data else keys[0]
	return np.asarray(data[key])


def to_dataframe(M: np.ndarray) -> pd.DataFrame:
	# If it matches the expected 105 columns, label them nicely; else fallback
	if M.ndim == 2 and M.shape[1] >= 105:
		cols = [
			"rat_id",
			"unit_id",
			"trial_num",
			"trial_type",
			"behavior",
		] + [f"bin_{i+1}" for i in range(100)]
		return pd.DataFrame(M[:, :105], columns=cols)
	# Generic fallback: simple numeric column names
	return pd.DataFrame(M)


if __name__ == "__main__":
	root = Path(__file__).parent
	mat_path = root / "Neuronal Data" / "PFC_str_6.mat"

	M = load_main_matrix(mat_path)
	df = to_dataframe(M)

	print("Variables loaded from .mat and converted to DataFrame:")
	print("shape:", df.shape)
	print(df.head())

	out_csv = mat_path.with_suffix("")
	out_csv = out_csv.parent / f"{out_csv.stem}.csv"
	df.to_csv(out_csv, index=False)
	print("Saved:", out_csv)
