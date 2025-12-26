# run: python initCsv.py path\to\file.mat
# output: csv files in csv_out/<file_basename>/

import os
import sys 
import numpy as np
from scipy.io import loadmat

mat_path = sys.argv[1]  # get input .mat path
out_dir = "csv_out"  # base output folder
base_name = os.path.splitext(os.path.basename(mat_path))[0]  # file name without extension
base_out = os.path.join(out_dir, base_name)  # per-file output subfolder
os.makedirs(base_out, exist_ok=True)  # create output folder if missing

data = loadmat(mat_path)  # load matlab variables

for name, value in data.items():  # iterate variables
    # if name.startswith("__"):  # skip metadata keys
    #     continue
    if isinstance(value, np.ndarray) and value.dtype.kind in {"f", "i", "u"}:  # only numeric arrays
        if value.ndim <= 2:  # handle 1d/2d arrays directly
            arr = value if value.ndim > 1 else value.reshape(1, -1)  # ensure 2d shape
            fmt = "%.6g" if arr.dtype.kind == "f" else "%d"  # choose float/int format
            np.savetxt(os.path.join(base_out, f"{name}.csv"), arr, delimiter=",", fmt=fmt)  # write csv file
        else:  # for 3d+ arrays, save slices along axis 0
            for i in range(value.shape[0]):  # loop slices
                arr = value[i]  # take slice
                if arr.ndim == 1:  # make row for 1d
                    arr = arr.reshape(1, -1)
                fmt = "%.6g" if arr.dtype.kind == "f" else "%d"  # choose format per dtype
                np.savetxt(os.path.join(base_out, f"{name}_slice{i}.csv"), arr, delimiter=",", fmt=fmt)  # write slice

print("done")

