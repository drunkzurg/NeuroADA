#!/bin/bash
#SBATCH --time=1:00:00
#SBATCH --job-name=guided_bgpfa
#SBATCH --partition=gpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=250G
#SBATCH --time=14:00:00
#SBATCH --output=magnolia-hpc/logs/%x.%j.out
#SBATCH --error=magnolia-hpc/logs/%x.%j.err
#SBATCH --mail-user=bpaudel2@go.olemiss.edu
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO_DIR"

echo "CWD: $(pwd), REPO_DIR: $REPO_DIR"
mkdir -p ./magnolia-hpc/logs

LOCAL_BASE="${SLURM_TMPDIR:-/local/${USER}/neuroada/${SLURM_JOB_ID}}"
mkdir -p "$LOCAL_BASE/tmp" "$LOCAL_BASE/pip-cache"
export TMPDIR="$LOCAL_BASE/tmp"
export PIP_CACHE_DIR="$LOCAL_BASE/pip-cache"
export AUTO_GIT_PUSH=1

module purge
module load cuda12.8/toolkit/12.8.1
module load python312

VENV="$REPO_DIR/magnolia-hpc/.venv"
if [ ! -d "$VENV" ]; then
  python -m venv "$VENV"
fi
source "$VENV/bin/activate"

python -m pip install -r magnolia-hpc/requirements.txt

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="1"
export OPENBLAS_NUM_THREADS="1"
export NUMEXPR_NUM_THREADS="1"
export NCCL_DEBUG=INFO

if [ "$#" -ge 1 ]; then
  MODE="$1"
  RATS_BATCH="all"
  if [ "$MODE" = "rats-con" ]; then
    RATS_BATCH="con"
  elif [ "$MODE" = "rats-str" ]; then
    RATS_BATCH="str"
  elif [ "$MODE" = "rats-all" ]; then
    RATS_BATCH="all"
  else
    echo "Unknown mode: $MODE (expected: rats-con|rats-str|rats-all)" >&2
    exit 2
  fi

  python magnolia-hpc/guidedBgpfa-hpc.py \
    PFC_con_6.csv PFC_str_6.csv \
    --rats-batch "$RATS_BATCH" \
    --run-id "$SLURM_JOB_ID" \
    --runs-dir "$REPO_DIR/magnolia-hpc/runs-seen"
else
  # Backward compatible default: run one subject using guidedBgpfa-hpc.py defaults.
  python magnolia-hpc/guidedBgpfa-hpc.py \
    --run-id "$SLURM_JOB_ID" \
    --runs-dir "$REPO_DIR/magnolia-hpc/runs-seen"
fi

if [ "${AUTO_GIT_PUSH:-0}" = "1" ]; then
  if [ -n "$(git status --porcelain)" ]; then
    git add -A
    git commit -m "HPCwoods $(date '+%m-%d %H:%M:%S')"
    git push
  fi
fi
