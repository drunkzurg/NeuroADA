# single_neuron_pipeline.py
# lowercased comments throughout
# pipeline:
# - load dataset(s)
# - detect 100 time-bin columns (bins are expected in cols 6..105 or named with 'bin' prefix)
# - compute per-unit auroc (5-fold cv logistic) to rank neurons
# - bootstrap auroc for top-n to estimate ci
# - choose best neuron (highest mean auroc)
# - train final l1-regularized logistic classifier on that neuron's 100-bin signature
# - report performance (cv auc, accuracy, precision/recall)
# - save model, selected time-bins (nonzero coefs), and per-trial signature+label files (txt)
# - save summary results (csv)
#
# notes:
# - this script assumes you only have binary behavior (0/1). it builds binary predictors.
# - if press_time exists, this script will still work (it ignores timings) because target is binary.
# - if unit numbering isn't numeric or is not the 'unit' column name, adapt the 'unit_col' variable.

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
import joblib
import warnings
warnings.filterwarnings("ignore")

# ----------------- config -----------------
data_paths = {
    "control": "Neuronal Data/PFC_con_6.csv",
    "stress":  "Neuronal Data/PFC_str_6.csv"
}
# which dataset to run; you can loop both if you want
dataset_key = "control"   # choose "control" or "stress" or set to None to process both
unit_col = "unit_id"      # column identifying neuron/unit
behavior_col = "behavior" # binary 0/1 target
rat_col = "rat_id"        # optional rat id column
trial_col = "trial_num"   # optional trial id column

top_n_to_bootstrap = 10   # number of top neurons to bootstrap
n_boot = 500              # bootstrap iterations for auc ci
cv_folds = 5              # cv for auc estimation and final eval
model_outdir = "single_neuron_models"
os.makedirs(model_outdir, exist_ok=True)
results_dir = "single_neuron_results"
os.makedirs(results_dir, exist_ok=True)
random_state = 12345
# ------------------------------------------

np.random.seed(random_state)

# ---------- helper functions ----------
def detect_bin_columns(df, expected_n=100):
    """
    detect columns corresponding to the 100 time bins.
    common formats:
      - columns named bin_0 ... bin_99
      - columns 6..105 if csv has no headers
      - columns '0','1',... but we prefer 'bin' prefix
    returns list of column names in correct order.
    """
    # look for explicit 'bin' prefix
    bin_cols = [c for c in df.columns if str(c).lower().startswith("bin")]
    if len(bin_cols) >= expected_n:
        # sort by trailing number
        try:
            bin_cols = sorted(bin_cols, key=lambda x: int(''.join([ch for ch in str(x) if ch.isdigit()])))
        except Exception:
            bin_cols = sorted(bin_cols)
        return bin_cols[:expected_n]

    # look for columns that are purely numeric names '0','1',...
    numeric_cols = [c for c in df.columns if str(c).isdigit()]
    if len(numeric_cols) >= expected_n:
        numeric_cols = sorted(numeric_cols, key=lambda x: int(x))
        return numeric_cols[:expected_n]

    # fallback: assume bins are last expected_n columns
    if df.shape[1] >= expected_n + 5:
        return list(df.columns[-expected_n:])

    raise ValueError(f"could not detect {expected_n} bin columns automatically; inspect your csv headers.")

def load_csv(path):
    """load csv into dataframe; try common fixes for whitespace and unnamed cols"""
    df = pd.read_csv(path)
    # normalize column names
    df.columns = [str(c).strip() for c in df.columns]
    return df

def per_unit_auc(df, bin_cols, unit_col=unit_col, behavior_col=behavior_col, cv=5):
    """
    compute auroc for every unit by performing cv logistic on the 100-bin signature.
    returns dataframe with unit, n_trials, mean_cv_auc
    """
    units = df[unit_col].unique()
    rows = []
    for u in units:
        d = df[df[unit_col] == u]
        X = d[bin_cols].values
        y = d[behavior_col].values
        if len(np.unique(y)) < 2:
            auc_mean = 0.5
        else:
            clf = LogisticRegression(penalty='l2', solver='liblinear', max_iter=1000)
            try:
                scores = cross_val_score(clf, X, y, cv=cv, scoring='roc_auc')
                auc_mean = float(np.mean(scores))
            except Exception as e:
                # fallback: train on full set and compute auc
                try:
                    clf.fit(X, y)
                    probs = clf.predict_proba(X)[:,1]
                    auc_mean = roc_auc_score(y, probs)
                except Exception:
                    auc_mean = 0.5
        rows.append({"unit": u, "n_trials": len(d), "mean_cv_auc": auc_mean})
    res = pd.DataFrame(rows).sort_values("mean_cv_auc", ascending=False).reset_index(drop=True)
    return res

def bootstrap_auc_for_unit(df, bin_cols, unit, n_boot=200, behavior_col=behavior_col):
    """
    bootstrap auroc for a single unit by sampling trials with replacement
    returns array of bootstrapped aurocs
    """
    d = df[df[unit_col] == unit].reset_index(drop=True)
    X_full = d[bin_cols].values
    y_full = d[behavior_col].values
    n = len(y_full)
    if n < 10:
        # too few trials to bootstrap meaningfully
        return np.array([0.5])
    rng = np.random.RandomState(random_state)
    aucs = []
    for i in range(n_boot):
        idx = rng.randint(0, n, n)
        Xb = X_full[idx]
        yb = y_full[idx]
        if len(np.unique(yb)) < 2:
            aucs.append(0.5)
            continue
        clf = LogisticRegression(penalty='l2', solver='liblinear', max_iter=1000)
        try:
            clf.fit(Xb, yb)
            prob = clf.predict_proba(Xb)[:,1]
            aucs.append(roc_auc_score(yb, prob))
        except Exception:
            aucs.append(0.5)
    return np.array(aucs)

def train_sparse_logistic(df, bin_cols, unit, C=1.0, penalty='l1', solver='saga', max_iter=2000):
    """
    train sparse logistic on a single unit's signature.
    returns trained model, scaler, and evaluation metrics (cv auc etc)
    """
    d = df[df[unit_col] == unit].reset_index(drop=True)
    X = d[bin_cols].values
    y = d[behavior_col].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    # logistic with l1 for sparsity
    clf = LogisticRegression(penalty=penalty, C=C, solver=solver, max_iter=max_iter, random_state=random_state)
    clf.fit(Xs, y)
    # cross-validated metrics
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    aucs = cross_val_score(LogisticRegression(penalty=penalty, C=C, solver=solver, max_iter=max_iter, random_state=random_state),
                            Xs, y, cv=cv, scoring='roc_auc')
    accs = cross_val_score(LogisticRegression(penalty=penalty, C=C, solver=solver, max_iter=max_iter, random_state=random_state),
                            Xs, y, cv=cv, scoring='accuracy')
    # for reporting, get predictions on full set
    probs = clf.predict_proba(Xs)[:,1]
    preds = (probs >= 0.5).astype(int)
    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds, zero_division=0)
    rec = recall_score(y, preds, zero_division=0)
    coef = clf.coef_.ravel()  # length 100
    nonzero_indices = np.where(np.abs(coef) > 1e-8)[0].tolist()
    return {
        "model": clf,
        "scaler": scaler,
        "cv_auc_mean": float(np.mean(aucs)),
        "cv_auc_std": float(np.std(aucs)),
        "cv_acc_mean": float(np.mean(accs)),
        "coef": coef,
        "nonzero_indices": nonzero_indices,
        "full_accuracy": acc,
        "full_precision": prec,
        "full_recall": rec,
        "probs_full": probs,
        "preds_full": preds,
        "X_scaled": Xs,
        "X_raw": X,
        "y": y
    }

# ----------------- main pipeline -----------------
def run_single_neuron_pipeline(csv_path, out_prefix, top_n_boot=top_n_to_bootstrap, n_bootstrap=n_boot):
    print(f"loading {csv_path} ...")
    df = load_csv(csv_path)
    bin_cols = detect_bin_columns(df, expected_n=100)
    print(f"detected {len(bin_cols)} bin columns; sample: {bin_cols[:5]} ... {bin_cols[-5:]}")
    # ensure required cols exist
    if unit_col not in df.columns:
        # try 'unit' numeric in first column if no header
        raise ValueError(f"unit column '{unit_col}' not found in csv columns: {df.columns.tolist()}")
    if behavior_col not in df.columns:
        raise ValueError(f"behavior column '{behavior_col}' not found - need binary 0/1 target.")

    # compute per-unit auc ranking
    print("computing per-unit cv auroc (this may take a bit)...")
    unit_auc_df = per_unit_auc(df, bin_cols, unit_col=unit_col, behavior_col=behavior_col, cv=cv_folds)
    unit_auc_df.to_csv(os.path.join(results_dir, f"{out_prefix}_unit_auc.csv"), index=False)
    print("top units by mean cv auc:")
    print(unit_auc_df.head(10))

    # bootstrap auroc for the top n units for stability
    top_units = unit_auc_df.head(top_n_boot)['unit'].tolist()
    boot_results = []
    print(f"bootstrapping auroc for top {len(top_units)} units (n_boot={n_bootstrap}) ...")
    for u in top_units:
        aucs = bootstrap_auc_for_unit(df, bin_cols, u, n_boot=n_bootstrap)
        mean = float(np.mean(aucs))
        lo, hi = np.percentile(aucs, [2.5, 97.5])
        boot_results.append({"unit": u, "boot_mean": mean, "boot_2.5": lo, "boot_97.5": hi})
        print(f"unit {u}: boot mean auc {mean:.3f} ci [{lo:.3f}, {hi:.3f}]")
    boot_df = pd.DataFrame(boot_results).sort_values("boot_mean", ascending=False)
    boot_df.to_csv(os.path.join(results_dir, f"{out_prefix}_bootstrap_top{top_n_boot}.csv"), index=False)

    # choose best unit by boot_mean if available else mean_cv_auc
    if not boot_df.empty:
        best_unit = int(boot_df.sort_values("boot_mean", ascending=False).iloc[0]["unit"])
    else:
        best_unit = int(unit_auc_df.iloc[0]["unit"])
    print(f"selected best unit: {best_unit}")

    # train final sparse logistic for best unit
    print(f"training sparse logistic model for unit {best_unit} ...")
    train_res = train_sparse_logistic(df, bin_cols, best_unit, C=1.0, penalty='l1', solver='saga', max_iter=2000)
    model = train_res["model"]
    scaler = train_res["scaler"]
    # save model+scaler
    model_filename = os.path.join(model_outdir, f"{out_prefix}_unit{best_unit}_l1logreg.joblib")
    joblib.dump({"model": model, "scaler": scaler, "bin_cols": bin_cols, "unit": best_unit}, model_filename)
    print("saved model to", model_filename)

    # save nonzero coefficients (selected time bins)
    nonzero_idx = train_res["nonzero_indices"]
    coef = train_res["coef"]
    sel_df = pd.DataFrame({
        "bin_index": list(range(len(coef))),
        "coef": coef
    })
    sel_df["selected"] = sel_df["coef"].abs() > 1e-8
    sel_df.to_csv(os.path.join(results_dir, f"{out_prefix}_unit{best_unit}_coef_bins.csv"), index=False)
    print(f"unit {best_unit} selected bins (indices):", nonzero_idx)

    # save per-trial signatures and labels for chosen unit to a txt file
    d = df[df[unit_col] == best_unit].reset_index(drop=True)
    sig_file = os.path.join(results_dir, f"{out_prefix}_unit{best_unit}_signatures.txt")
    # write header line
    with open(sig_file, "w") as f:
        header = ["trial", "rat", "unit", "trial_type", behavior_col] + [f"bin{i}" for i in range(len(bin_cols))]
        f.write("\t".join(header) + "\n")
        for idx, row in d.iterrows():
            vals = [str(row.get(trial_col, idx)), str(row.get(rat_col, "")), str(row[unit_col]), str(row.get("trial_type", "")), str(int(row[behavior_col]))]
            bins = [str(row[c]) for c in bin_cols]
            f.write("\t".join(vals + bins) + "\n")
    print("saved per-trial signatures to", sig_file)

    # also write a compact 'signatures that predict lever choice' text file:
    # we'll save mean signature for press trials and for no-press trials for this unit
    press_mean = d[d[behavior_col] == 1][bin_cols].mean().values if any(d[behavior_col] == 1) else np.zeros(len(bin_cols))
    nopress_mean = d[d[behavior_col] == 0][bin_cols].mean().values if any(d[behavior_col] == 0) else np.zeros(len(bin_cols))
    summary_sig_file = os.path.join(results_dir, f"{out_prefix}_unit{best_unit}_mean_signatures.txt")
    with open(summary_sig_file, "w") as f:
        f.write("# mean signature vectors for unit {}\n".format(best_unit))
        f.write("# first line = mean signature for press trials (length {})\n".format(len(press_mean)))
        f.write("\t".join([f"{x:.6g}" for x in press_mean]) + "\n")
        f.write("# second line = mean signature for no-press trials\n")
        f.write("\t".join([f"{x:.6g}" for x in nopress_mean]) + "\n")
    print("saved mean signatures to", summary_sig_file)

    # write final summary metrics
    summary = {
        "dataset": out_prefix,
        "best_unit": best_unit,
        "mean_cv_auc_of_best": float(train_res["cv_auc_mean"]),
        "cv_auc_std": float(train_res["cv_auc_std"]),
        "full_accuracy": float(train_res["full_accuracy"]),
        "full_precision": float(train_res["full_precision"]),
        "full_recall": float(train_res["full_recall"]),
        "n_selected_bins": len(nonzero_idx)
    }
    pd.DataFrame([summary]).to_csv(os.path.join(results_dir, f"{out_prefix}_unit{best_unit}_summary.csv"), index=False)
    print("pipeline finished for", out_prefix)
    return {
        "best_unit": best_unit,
        "unit_auc_df": unit_auc_df,
        "bootstrap_df": boot_df,
        "train_res": train_res,
        "model_path": model_filename,
        "signatures_txt": sig_file,
        "mean_signatures_txt": summary_sig_file
    }

# --------------- run ---------------
if __name__ == "__main__":
    if dataset_key is None:
        # run both
        outputs = {}
        for key, path in data_paths.items():
            print("== processing", key)
            outputs[key] = run_single_neuron_pipeline(path, out_prefix=key, top_n_boot=top_n_to_bootstrap, n_bootstrap=n_boot)
    else:
        path = data_paths[dataset_key]
        out = run_single_neuron_pipeline(path, out_prefix=dataset_key, top_n_boot=top_n_to_bootstrap, n_bootstrap=n_boot)
        print("results saved under", results_dir)
