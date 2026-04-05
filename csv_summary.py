
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ==================== User configuration ====================

# List the CSVs you want summarized.
# Paths can be absolute or relative to the repo root.
DEFAULT_CSV_PATHS: list[str] = [
	"PFC_con_6.csv",
	"PFC_str_6.csv",
]

# Trial ranges (inclusive)
EXT_TRIAL_MIN = 51
EXT_TRIAL_MAX = 150


# ==================== Implementation ====================


META_COLS = ["rat_id", "unit_id", "trial_num", "trial_type", "behavior"]


@dataclass(frozen=True)
class PhaseStats:
	name: str
	n_trials: int
	press_n: int
	nopress_n: int
	dsplus_n: int
	dsminus_n: int
	dsplus_press_n: int
	dsplus_nopress_n: int
	dsminus_press_n: int
	dsminus_nopress_n: int

	@property
	def press_pct(self) -> float:
		return 100.0 * float(self.press_n) / float(self.n_trials) if self.n_trials > 0 else float("nan")

	@property
	def nopress_pct(self) -> float:
		return 100.0 * float(self.nopress_n) / float(self.n_trials) if self.n_trials > 0 else float("nan")

	@property
	def dsplus_press_pct(self) -> float:
		return (
			100.0 * float(self.dsplus_press_n) / float(self.dsplus_n)
			if self.dsplus_n > 0
			else float("nan")
		)

	@property
	def dsplus_nopress_pct(self) -> float:
		return (
			100.0 * float(self.dsplus_nopress_n) / float(self.dsplus_n)
			if self.dsplus_n > 0
			else float("nan")
		)

	@property
	def dsminus_press_pct(self) -> float:
		return (
			100.0 * float(self.dsminus_press_n) / float(self.dsminus_n)
			if self.dsminus_n > 0
			else float("nan")
		)

	@property
	def dsminus_nopress_pct(self) -> float:
		return (
			100.0 * float(self.dsminus_nopress_n) / float(self.dsminus_n)
			if self.dsminus_n > 0
			else float("nan")
		)


@dataclass(frozen=True)
class RatSummary:
	rat_id: int
	condition: str
	cell_count: int
	trial_min: int
	trial_max: int
	unique_trials: int
	inconsistent_behavior_trials: int
	inconsistent_trial_type_trials: int
	pre: PhaseStats
	ext: PhaseStats


def _infer_condition_from_path(csv_path: Path) -> str:
	s = str(csv_path.name).lower()
	# Project convention: *_con_* => control, *_str_* => stress
	if "_con_" in s or "control" in s or s.startswith("con"):
		return "control"
	if "_str_" in s or "stress" in s or s.startswith("str"):
		return "stress"
	# fallback: substring checks
	if "con" in s:
		return "control"
	if "str" in s:
		return "stress"
	return "unknown"


def _resolve_csv_path(p: str | Path) -> Path:
	"""Resolve a CSV path with a few repo-local fallbacks."""
	p = Path(p)
	if p.exists():
		return p
	# common locations in this repo
	candidates = [
		Path("csv_out") / p,
		Path("Neuronal Data") / p,
	]
	for c in candidates:
		if c.exists():
			return c
	raise FileNotFoundError(f"CSV not found: {p} (also tried: {[str(c) for c in candidates]})")


def _read_neuro_csv_meta(csv_path: Path) -> pd.DataFrame:
	"""Read only the 5 metadata columns from a headerless neural CSV."""
	csv_path = Path(csv_path)
	# Use usecols to avoid loading the large bin_* matrix into memory.
	df = pd.read_csv(
		csv_path,
		header=None,
		usecols=list(range(5)),
		names=META_COLS,
		low_memory=False,
	)
	for c in META_COLS:
		df[c] = pd.to_numeric(df[c], errors="raise").astype(int)
	return df


def _assign_cell_ids_by_trial_resets_per_rat(df: pd.DataFrame) -> pd.DataFrame:
	"""Assign cell_id using the same reset rule as guidedBgpfa, but per rat.

	A new cell starts when trial_num decreases vs the previous row *within the same rat*.
	"""
	if df.empty:
		return df.copy()
	df = df.sort_index().copy()
	df["cell_id"] = 0
	for rat_id, grp in df.groupby("rat_id", sort=False):
		trial_num = grp["trial_num"].to_numpy(dtype=int)
		resets = np.zeros_like(trial_num, dtype=bool)
		if int(trial_num.size) >= 2:
			resets[1:] = trial_num[1:] < trial_num[:-1]
		cell_id = np.cumsum(resets).astype(int)
		df.loc[grp.index, "cell_id"] = cell_id
	return df


def _trial_level_labels(df_rat: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
	"""Collapse cell rows into a trial-level label table.

	Returns (trial_df, n_inconsistent_behavior_trials, n_inconsistent_trial_type_trials)
	"""
	if df_rat.empty:
		trial_df = pd.DataFrame({"trial_num": [], "behavior": [], "trial_type": []}).astype(int)
		return trial_df, 0, 0
	gb = df_rat.groupby("trial_num", sort=True)
	agg = gb[["behavior", "trial_type"]].agg(["min", "max", "first"])  # type: ignore[call-overload]
	beh_min = agg[("behavior", "min")].astype(int)
	beh_max = agg[("behavior", "max")].astype(int)
	tt_min = agg[("trial_type", "min")].astype(int)
	tt_max = agg[("trial_type", "max")].astype(int)
	beh_first = agg[("behavior", "first")].astype(int)
	tt_first = agg[("trial_type", "first")].astype(int)
	incons_beh = int(np.sum((beh_min != beh_max).to_numpy()))
	incons_tt = int(np.sum((tt_min != tt_max).to_numpy()))
	trial_df = pd.DataFrame(
		{
			"trial_num": beh_first.index.to_numpy(dtype=int),
			"behavior": beh_first.to_numpy(dtype=int),
			"trial_type": tt_first.to_numpy(dtype=int),
		}
	)
	return trial_df, incons_beh, incons_tt


def _phase_stats(trial_df: pd.DataFrame, *, name: str, tmin: int, tmax: int) -> PhaseStats:
	if trial_df.empty:
		return PhaseStats(
			name=name,
			n_trials=0,
			press_n=0,
			nopress_n=0,
			dsplus_n=0,
			dsminus_n=0,
			dsplus_press_n=0,
			dsplus_nopress_n=0,
			dsminus_press_n=0,
			dsminus_nopress_n=0,
		)
	use = trial_df[(trial_df["trial_num"] >= int(tmin)) & (trial_df["trial_num"] <= int(tmax))].copy()
	n = int(use.shape[0])
	beh = use["behavior"].to_numpy(dtype=int)
	tt = use["trial_type"].to_numpy(dtype=int)
	is_press = beh > 0
	is_dsplus = tt == 1

	press_n = int(np.sum(is_press))
	nopress_n = int(n - press_n)
	dsplus_n = int(np.sum(is_dsplus))
	dsminus_n = int(n - dsplus_n)

	dsplus_press_n = int(np.sum(is_dsplus & is_press))
	dsplus_nopress_n = int(np.sum(is_dsplus & (~is_press)))
	dsminus_press_n = int(np.sum((~is_dsplus) & is_press))
	dsminus_nopress_n = int(np.sum((~is_dsplus) & (~is_press)))

	return PhaseStats(
		name=name,
		n_trials=n,
		press_n=press_n,
		nopress_n=nopress_n,
		dsplus_n=dsplus_n,
		dsminus_n=dsminus_n,
		dsplus_press_n=dsplus_press_n,
		dsplus_nopress_n=dsplus_nopress_n,
		dsminus_press_n=dsminus_press_n,
		dsminus_nopress_n=dsminus_nopress_n,
	)


def summarize_csv(csv_path: Path) -> tuple[pd.DataFrame, list[RatSummary]]:
	resolved = _resolve_csv_path(csv_path)
	condition = _infer_condition_from_path(resolved)
	df = _read_neuro_csv_meta(resolved)
	df = _assign_cell_ids_by_trial_resets_per_rat(df)

	summaries: list[RatSummary] = []
	for rat_id, grp in df.groupby("rat_id", sort=True):
		grp = grp.sort_index().copy()
		cell_count = int(grp["cell_id"].nunique())
		trial_min = int(grp["trial_num"].min())
		trial_max = int(grp["trial_num"].max())
		trial_df, incon_beh, incon_tt = _trial_level_labels(grp)
		unique_trials = int(trial_df.shape[0])
		pre_max = int(max(0, int(EXT_TRIAL_MIN) - 1))
		pre = _phase_stats(trial_df, name="pre", tmin=1, tmax=pre_max)
		ext = _phase_stats(trial_df, name="ext", tmin=int(EXT_TRIAL_MIN), tmax=int(EXT_TRIAL_MAX))
		summaries.append(
			RatSummary(
				rat_id=int(rat_id),
				condition=str(condition),
				cell_count=int(cell_count),
				trial_min=int(trial_min),
				trial_max=int(trial_max),
				unique_trials=int(unique_trials),
				inconsistent_behavior_trials=int(incon_beh),
				inconsistent_trial_type_trials=int(incon_tt),
				pre=pre,
				ext=ext,
			)
		)
	return df, summaries


def _fmt_phase(p: PhaseStats) -> str:
	if p.n_trials <= 0:
		return f"{p.name}: n=0"
	return (
		f"{p.name}: n={p.n_trials} | "
		f"all: press={p.press_n} ({p.press_pct:.1f}%) no={p.nopress_n} ({p.nopress_pct:.1f}%) | "
		f"DS+: n={p.dsplus_n} press={p.dsplus_press_n} ({p.dsplus_press_pct:.1f}%) "
		f"no={p.dsplus_nopress_n} ({p.dsplus_nopress_pct:.1f}%) | "
		f"DS-: n={p.dsminus_n} press={p.dsminus_press_n} ({p.dsminus_press_pct:.1f}%) "
		f"no={p.dsminus_nopress_n} ({p.dsminus_nopress_pct:.1f}%)"
	)


def write_summary_log(*, csv_paths: Iterable[str], out_path: Path) -> None:
	out_path = Path(out_path)
	out_path.parent.mkdir(parents=True, exist_ok=True)

	# Preserve input order exactly (including duplicates).
	paths_resolved: list[Path] = []
	for p in csv_paths:
		paths_resolved.append(_resolve_csv_path(str(p)))

	now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
	lines: list[str] = []
	lines.append(f"csv summary log | generated {now}")
	lines.append(f"extinction trials: {int(EXT_TRIAL_MIN)}..{int(EXT_TRIAL_MAX)}")
	lines.append(f"csvs: {len(paths_resolved)}")
	lines.append("")

	for csv_path in paths_resolved:
		cond = _infer_condition_from_path(csv_path)
		lines.append("=" * 78)
		lines.append(f"file: {csv_path}")
		lines.append(f"condition: {cond}")
		try:
			_, rat_summaries = summarize_csv(csv_path)
		except Exception as e:
			lines.append(f"ERROR: {type(e).__name__}: {e}")
			lines.append("")
			continue
		rats = [rs.rat_id for rs in rat_summaries]
		lines.append(f"rats: {rats}")
		for rs in rat_summaries:
			warn = []
			if rs.inconsistent_behavior_trials:
				warn.append(f"behavior_inconsistent_trials={rs.inconsistent_behavior_trials}")
			if rs.inconsistent_trial_type_trials:
				warn.append(f"trial_type_inconsistent_trials={rs.inconsistent_trial_type_trials}")
			wstr = (" | WARN " + ", ".join(warn)) if warn else ""
			lines.append(
				f"rat {rs.rat_id}: cells={rs.cell_count} (trial resets) | trials={rs.unique_trials} "
				f"(trial_num {rs.trial_min}..{rs.trial_max}){wstr}"
			)
			lines.append(f"  {_fmt_phase(rs.pre)}")
			lines.append(f"  {_fmt_phase(rs.ext)}")
		lines.append("")

	out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
	print(f"wrote: {out_path}")


def main() -> None:
	out_path = Path("csv_out") / "csv_log.txt"
	write_summary_log(csv_paths=DEFAULT_CSV_PATHS, out_path=out_path)


if __name__ == "__main__":
	main()

